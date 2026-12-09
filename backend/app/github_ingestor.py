from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import PurePosixPath
from typing import Any, Optional

from dotenv import load_dotenv
from github import Auth, Github
from github.GithubException import GithubException, RateLimitExceededException
from tree_sitter_language_pack import get_parser

from app.schemas import CodeChunk

logger = logging.getLogger(__name__)

IGNORED_DIRS = frozenset(
    {
        "node_modules",
        ".venv",
        "venv",
        "dist",
        "build",
        ".git",
    }
)

IGNORED_FILES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "poetry.lock",
    }
)

MAX_FILE_SIZE_BYTES = 100 * 1024  # 100 KB
MAX_REPOS = 6
MAX_SOURCE_FILES_PER_REPO = 25
SLIDING_WINDOW_SIZE = 80
SLIDING_WINDOW_STEP = 60
TIME_BUDGET_SECONDS = 14.0

MANIFEST_FILENAMES = {
    "package.json": "json",
    "requirements.txt": "text",
    "pom.xml": "xml",
    "dockerfile": "dockerfile",
    "readme.md": "markdown",
}

SOURCE_EXTENSION_LANGUAGE = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".java": "java",
    ".cpp": "cpp",
    ".go": "go",
}

CLASS_NODE_TYPES = frozenset(
    {
        "class_definition",
        "class_declaration",
        "interface_declaration",
        "enum_declaration",
        "record_declaration",
        "class_specifier",
        "struct_specifier",
        "type_declaration",
    }
)

FUNCTION_NODE_TYPES = frozenset(
    {
        "function_definition",
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "method_declaration",
        "constructor_declaration",
    }
)

WRAPPER_NODE_TYPES = frozenset(
    {
        "decorated_definition",
        "export_statement",
        "template_declaration",
    }
)

CONTAINER_BODY_TYPES = frozenset(
    {
        "block",
        "class_body",
        "interface_body",
        "enum_body",
        "field_declaration_list",
        "declaration_list",
    }
)


def _build_github_url(
    owner: str,
    repo_name: str,
    default_branch: str,
    file_path: str,
    start_line: int,
    end_line: int,
) -> str:
    clean_path = file_path.lstrip("/")
    return (
        f"https://github.com/{owner}/{repo_name}/blob/"
        f"{default_branch}/{clean_path}#L{start_line}-L{end_line}"
    )


def _should_skip_path(file_path: str, file_size: Optional[int] = None) -> bool:
    if file_size is not None and file_size > MAX_FILE_SIZE_BYTES:
        return True

    posix_path = PurePosixPath(file_path)
    if posix_path.name in IGNORED_FILES:
        return True

    # Check all directory segments for ignored directories
    if any(part in IGNORED_DIRS for part in posix_path.parts[:-1]):
        return True

    return False


def _detect_manifest_language(file_path: str) -> Optional[str]:
    posix_path = PurePosixPath(file_path)
    lower_name = posix_path.name.lower()

    if lower_name in MANIFEST_FILENAMES:
        # Match exact casing for standard manifests, case-insensitive for README.md
        if posix_path.name in {"package.json", "requirements.txt", "pom.xml", "Dockerfile"}:
            return MANIFEST_FILENAMES[lower_name]
        if lower_name == "readme.md":
            return "markdown"

    if (
        file_path.startswith(".github/workflows/")
        and posix_path.suffix.lower() in {".yml", ".yaml"}
    ):
        return "yaml"

    return None


def _detect_source_language(file_path: str) -> Optional[str]:
    suffix = PurePosixPath(file_path).suffix.lower()
    return SOURCE_EXTENSION_LANGUAGE.get(suffix)


def _sliding_window_chunks(
    content: str,
    repo_name: str,
    file_path: str,
    language: str,
    owner: str,
    default_branch: str,
) -> list[CodeChunk]:
    lines = content.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return []

    chunks: list[CodeChunk] = []
    start_idx = 0

    while start_idx < total_lines:
        end_idx = min(start_idx + SLIDING_WINDOW_SIZE, total_lines)
        snippet = "\n".join(lines[start_idx:end_idx])
        if snippet.strip():
            start_line = start_idx + 1
            end_line = end_idx
            chunks.append(
                CodeChunk(
                    repo_name=repo_name,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    language=language,
                    chunk_type="sliding_window",
                    content=snippet,
                    github_url=_build_github_url(
                        owner, repo_name, default_branch, file_path, start_line, end_line
                    ),
                )
            )
        if end_idx >= total_lines:
            break
        start_idx += SLIDING_WINDOW_STEP

    return chunks


def _node_line_span(node: Any) -> tuple[int, int]:
    start_row = node.start_point[0]
    end_row, end_col = node.end_point
    start_line = start_row + 1
    end_line = end_row if (end_col == 0 and end_row > start_row) else end_row + 1
    return start_line, max(start_line, end_line)


def _contains_arrow_or_fn_expr(node: Any) -> bool:
    """Return True if a variable/lexical declaration defines a function or arrow function."""
    for child in node.named_children:
        if child.type == "variable_declarator":
            for grandchild in child.named_children:
                if grandchild.type in {"arrow_function", "function_expression", "generator_function"}:
                    return True
    return False


def _unwrap_definition_node(node: Any) -> Any:
    """Return the inner class/function node if wrapped by decorators, exports, or templates."""
    if node.type not in WRAPPER_NODE_TYPES:
        return node

    for child in node.named_children:
        if (
            child.type in CLASS_NODE_TYPES
            or child.type in FUNCTION_NODE_TYPES
            or (
                child.type in {"lexical_declaration", "variable_declaration"}
                and _contains_arrow_or_fn_expr(child)
            )
        ):
            return child
        if child.type in WRAPPER_NODE_TYPES:
            unwrapped = _unwrap_definition_node(child)
            if unwrapped is not child:
                return unwrapped
    return node


def _extract_ast_chunks(
    content: str,
    language: str,
    repo_name: str,
    file_path: str,
    owner: str,
    default_branch: str,
) -> list[CodeChunk]:
    lines = content.splitlines()
    if not lines:
        return []

    try:
        parser = get_parser(language)
        tree = parser.parse(content.encode("utf-8"))
    except Exception as exc:
        logger.debug("AST parsing failed for %s (%s): %s", file_path, language, exc)
        return _sliding_window_chunks(
            content, repo_name, file_path, language, owner, default_branch
        )

    root = tree.root_node
    chunks: list[CodeChunk] = []

    def emit_chunk(span_node: Any, chunk_type: str) -> None:
        start_line, end_line = _node_line_span(span_node)
        snippet = "\n".join(lines[start_line - 1 : end_line])
        if not snippet.strip():
            return
        chunks.append(
            CodeChunk(
                repo_name=repo_name,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                language=language,
                chunk_type=chunk_type,
                content=snippet,
                github_url=_build_github_url(
                    owner, repo_name, default_branch, file_path, start_line, end_line
                ),
            )
        )

    def collect_class_members(class_node: Any) -> None:
        for child in class_node.named_children:
            if child.type in CONTAINER_BODY_TYPES:
                for member in child.named_children:
                    process_node(member, inside_class=True)

    def process_node(node: Any, inside_class: bool = False) -> None:
        target = _unwrap_definition_node(node)

        if target.type in CLASS_NODE_TYPES:
            # Skip C++ forward declarations without a body
            if target.type in {"class_specifier", "struct_specifier"} and not any(
                c.type == "field_declaration_list" for c in target.named_children
            ):
                return
            emit_chunk(node, "class")
            collect_class_members(target)
            return

        if target.type in FUNCTION_NODE_TYPES or (
            target.type in {"lexical_declaration", "variable_declaration"}
            and _contains_arrow_or_fn_expr(target)
        ):
            emit_chunk(node, "method" if inside_class else "function")
            return

        if target.type == "namespace_definition":
            for child in target.named_children:
                if child.type == "declaration_list":
                    for subnode in child.named_children:
                        process_node(subnode, inside_class=False)

    for top_node in root.named_children:
        process_node(top_node, inside_class=False)

    if root.has_error or not chunks:
        return _sliding_window_chunks(
            content, repo_name, file_path, language, owner, default_branch
        )

    return chunks


class GitHubIngestor:
    """Ingests public non-forked GitHub repositories into structured CodeChunk objects."""

    def __init__(self, token: Optional[str] = None) -> None:
        load_dotenv()
        resolved_token = (token if token is not None else os.getenv("GITHUB_TOKEN", "")).strip()
        if resolved_token:
            self._client = Github(auth=Auth.Token(resolved_token))
        else:
            self._client = Github()

    def _fetch_file_text(
        self,
        repo: Any,
        file_path: str,
        default_branch: str,
        rate_limited: threading.Event,
    ) -> Optional[str]:
        if rate_limited.is_set():
            return None
        try:
            content_file = repo.get_contents(file_path, ref=default_branch)
            if isinstance(content_file, list):
                return None
            if getattr(content_file, "size", 0) > MAX_FILE_SIZE_BYTES:
                return None
            raw_bytes = content_file.decoded_content
            text = raw_bytes.decode("utf-8", errors="replace")
            if "\x00" in text:
                return None
            return text
        except RateLimitExceededException:
            rate_limited.set()
            logger.warning("GitHub API rate limit exceeded while fetching %s", file_path)
            return None
        except GithubException as exc:
            if exc.status in {403, 429} and "rate limit" in str(exc).lower():
                rate_limited.set()
                logger.warning("GitHub API rate limit reached: %s", exc)
            else:
                logger.debug("Failed to fetch %s: %s", file_path, exc)
            return None
        except Exception as exc:
            logger.debug("Unexpected error fetching %s: %s", file_path, exc)
            return None

    def _get_recent_public_repos(self, github_username: str) -> list[Any]:
        try:
            user = self._client.get_user(github_username)
            repos_paginated = user.get_repos(sort="pushed", direction="desc")
        except RateLimitExceededException:
            logger.warning("GitHub rate limit exceeded fetching user %s", github_username)
            return []
        except GithubException as exc:
            logger.warning("GitHub error fetching repos for %s: %s", github_username, exc)
            return []

        candidates: list[Any] = []
        try:
            for idx, repo in enumerate(repos_paginated):
                if idx >= 40:
                    break
                if repo.fork is False and not getattr(repo, "private", False):
                    candidates.append(repo)
        except RateLimitExceededException:
            logger.warning("GitHub rate limit exceeded iterating repos for %s", github_username)
        except GithubException as exc:
            logger.warning("GitHub error iterating repos for %s: %s", github_username, exc)

        candidates.sort(
            key=lambda r: r.pushed_at.timestamp() if getattr(r, "pushed_at", None) else 0.0,
            reverse=True,
        )
        return candidates[:MAX_REPOS]

    def _ingest_repo(
        self,
        repo: Any,
        github_username: str,
        rate_limited: threading.Event,
        deadline: float,
    ) -> list[CodeChunk]:
        if rate_limited.is_set() or time.monotonic() >= deadline:
            return []

        if getattr(repo, "size", None) == 0:
            return []

        default_branch = getattr(repo, "default_branch", None) or "main"
        owner = repo.owner.login if getattr(repo, "owner", None) else github_username
        repo_name = repo.name

        try:
            tree = repo.get_git_tree(default_branch, recursive=True)
        except RateLimitExceededException:
            rate_limited.set()
            logger.warning("GitHub rate limit exceeded reading tree for %s", repo_name)
            return []
        except GithubException as exc:
            if exc.status in {404, 409}:
                # Empty repository or missing branch
                logger.info("Skipping empty or inaccessible repo %s: %s", repo_name, exc)
            elif exc.status in {403, 429} and "rate limit" in str(exc).lower():
                rate_limited.set()
                logger.warning("GitHub rate limit reached reading tree for %s", repo_name)
            else:
                logger.warning("GitHub error reading tree for %s: %s", repo_name, exc)
            return []

        manifest_paths: list[tuple[str, str]] = []
        source_paths: list[tuple[str, str]] = []

        for element in getattr(tree, "tree", []):
            if getattr(element, "type", None) != "blob":
                continue

            file_path = element.path
            file_size = getattr(element, "size", None)
            if _should_skip_path(file_path, file_size):
                continue

            manifest_lang = _detect_manifest_language(file_path)
            if manifest_lang is not None:
                manifest_paths.append((file_path, manifest_lang))
                continue

            source_lang = _detect_source_language(file_path)
            if source_lang is not None:
                source_paths.append((file_path, source_lang))

        # Prioritize shallower, concise source files first and cap per-repo source fetches
        source_paths.sort(key=lambda item: (item[0].count("/"), len(item[0])))
        selected_files: list[tuple[str, str, bool]] = [
            (path, lang, True) for path, lang in manifest_paths
        ] + [
            (path, lang, False) for path, lang in source_paths[:MAX_SOURCE_FILES_PER_REPO]
        ]

        if not selected_files:
            return []

        chunks: list[CodeChunk] = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_meta = {
                executor.submit(
                    self._fetch_file_text, repo, file_path, default_branch, rate_limited
                ): (file_path, lang, is_manifest)
                for file_path, lang, is_manifest in selected_files
                if not rate_limited.is_set() and time.monotonic() < deadline
            }

            for future in as_completed(future_to_meta):
                file_path, lang, is_manifest = future_to_meta[future]
                text = future.result()
                if not text or not text.strip():
                    continue

                if is_manifest:
                    lines = text.splitlines()
                    start_line = 1
                    end_line = max(1, len(lines))
                    chunks.append(
                        CodeChunk(
                            repo_name=repo_name,
                            file_path=file_path,
                            start_line=start_line,
                            end_line=end_line,
                            language=lang,
                            chunk_type="manifest",
                            content=text,
                            github_url=_build_github_url(
                                owner, repo_name, default_branch, file_path, start_line, end_line
                            ),
                        )
                    )
                else:
                    chunks.extend(
                        _extract_ast_chunks(
                            content=text,
                            language=lang,
                            repo_name=repo_name,
                            file_path=file_path,
                            owner=owner,
                            default_branch=default_branch,
                        )
                    )

        return chunks

    def ingest(self, github_username: str) -> list[CodeChunk]:
        """Fetch and parse the top 6 most recently active public non-forked repositories."""
        deadline = time.monotonic() + TIME_BUDGET_SECONDS
        rate_limited = threading.Event()
        repos = self._get_recent_public_repos(github_username)
        if not repos:
            return []

        all_chunks: list[CodeChunk] = []
        for repo in repos:
            if rate_limited.is_set() or time.monotonic() >= deadline:
                break
            all_chunks.extend(
                self._ingest_repo(repo, github_username, rate_limited, deadline)
            )
        return all_chunks


def ingest_github_repos(github_username: str, token: Optional[str] = None) -> list[CodeChunk]:
    """Convenience function to ingest a GitHub user's recent public repositories."""
    return GitHubIngestor(token=token).ingest(github_username)
