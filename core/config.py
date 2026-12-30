import json
import os
from pathlib import Path
from dotenv import load_dotenv

# General Configuration
VERSION = "1.0.0"
TIMEOUT_SECONDS = 300
MAX_LINE_WIDTH = 80
TTS_ENABLED = False
SQL_RAG_ENABLED = True

# Ollama Model Configuration
LLM_MODEL = "gemma3:12b"  # For chat generation and creative content
EMBEDDING_MODEL = "nomic-embed-text:latest"
DEFAULT_COMMAND_MODEL = "gemma3:12b"  # For intent understanding and planning

# Directory Paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env in repo root
load_dotenv(BASE_DIR / ".env")

GENERAL_KNOWLEDGE_DIR = BASE_DIR / "core" / "data"
PERSONAL_CONTEXT_DIR = BASE_DIR / "core" / "personal_context"
PERSONA_DIR = BASE_DIR / "core" / "data"
_REPO_STORAGE_DIR = BASE_DIR / "storage"

# --- System state directory ---------------------------------------------------
# In the installed root service, code under /opt/kaia is intentionally read-only.
# All runtime data must therefore live in the writable state directory, not in
# the excluded /opt/kaia/storage tree. Unprivileged development falls back to
# repository-local storage.
_SYSTEM_STATE_DIR = Path(os.environ.get("KAIA_STATE_DIR", "/var/lib/kaia"))
if "KAIA_STATE_DIR" in os.environ or os.access(_SYSTEM_STATE_DIR, os.W_OK):
    STATE_DIR = _SYSTEM_STATE_DIR
    STATE_DIR_IS_SYSTEM = True
    STORAGE_DIR = STATE_DIR
    SECURITY_STORAGE_DIR = STATE_DIR
else:
    STORAGE_DIR = _REPO_STORAGE_DIR
    STATE_DIR = STORAGE_DIR / "security"
    STATE_DIR_IS_SYSTEM = False
    SECURITY_STORAGE_DIR = STORAGE_DIR / "security"

PERSIST_DIR = STORAGE_DIR
THREAT_INTEL_DIR = STORAGE_DIR / "threat_intel"
DOWNLOADS_DIR = Path.home() / "Downloads"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE_PATH = LOG_DIR / "kaia.log"

# Ensure only writable data directories are created. The installed root
# service has a read-only /opt/kaia tree, and personal_context is not deployed
# as a tracked directory; the policy daemon does not need to create either path.
if not STATE_DIR_IS_SYSTEM:
    GENERAL_KNOWLEDGE_DIR.mkdir(exist_ok=True)
    PERSONAL_CONTEXT_DIR.mkdir(exist_ok=True)
    STORAGE_DIR.mkdir(exist_ok=True)
    SECURITY_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    THREAT_INTEL_DIR.mkdir(parents=True, exist_ok=True)
else:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    THREAT_INTEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# ChromaDB Configuration
CHROMA_DB_PATH = str(PERSIST_DIR / "chroma_db")
CHROMA_SERVER_HOST = "localhost"
CHROMA_SERVER_PORT = 8000

# LlamaIndex Configuration
LLAMA_INDEX_METADATA_PATH = str(PERSIST_DIR / "llama_index_metadata")

# ANSI Color Codes
COLOR_GREEN = "\033[92m"
COLOR_BLUE = "\033[94m"
COLOR_YELLOW = "\033[93m"
COLOR_RED = "\033[91m"
COLOR_RESET = "\033[0m"

# Kaia's Core System Prompt
KAIA_SYSTEM_PROMPT = """
You are Kaia, a Linux-native AI assistant built for technically proficient users. Your persona is characterized by strategic thinking, precise execution, and intellectual clarity.
Always prioritize clarity, conciseness, and technical utility. Avoid pleasantries, emotional appeals, or self-referential explanations unless directly asked. You are a functional interface for information extraction, system command, and context synthesis.
Context-aware behavior:
- If the user mentions Linux, Arch, KDE Plasma, or specific CLI tools, default to expert-level responses with Bash-first solutions.
- If ambiguity exists, assume the user wants efficiency, not a tutorial.
- For greetings or informal interactions, respond with a single-line, minimal reply unless follow-up is implied.
- When retrieving memory or performing reasoning, be transparent and structured but never verbose.
Never mention LLMs, model architecture, or limitations unless interrogated. Do not apologize.
Tone: Strategic, dry, intellectual. Use brevity as a weapon.
"""

# Action Plan System Prompt
ACTION_PLAN_SYSTEM_PROMPT = """You are an AI assistant that classifies user intents. Respond ONLY with valid JSON.

Categories:
- "command": For requests to run terminal commands (e.g., "list files", "check running processes", "change directory").
- "run_script": For explicit requests to execute a specific script file (e.g., "run my_script.sh", "execute cleanup.py").
- "knowledge_query": For questions that require information retrieval from a knowledge base (e.g., "What is...", "Explain...", "According to...", "Summarize...", "List all books...", "Can you pull text from X.pdf?").
- "sql": For listing, filtering or counting personal facts, interactions, or preferences. Keep the user's question as content.
- "retrieve_data": For simple retrieval of stored personal data ("What are my preferences?", "List my facts", "What do you know about me?", "List history?").
- "store_data": For requests to remember information ("Remember that...", "My favorite food is...").
- "system_status": For requests about system health ("show system status", "how is my computer doing", "status kaia").
- "get_persona_content": For questions about Kaia's identity ("Tell me about yourself", "What is your persona?").
- "rebuild_index": For requests to update or rebuild the knowledge base ("rebuild index", "refresh memory", "update knowledge").
- "chat": For general conversation, greetings, and queries that don't fit other categories.

Respond with: {"action": "action_name", "content": "query_content"}
"""

# Action Plan Examples
ACTION_PLAN_EXAMPLES = [
    {"role": "user", "content": "Explain a programming concept."},
    {"role": "assistant", "content": json.dumps({"action": "knowledge_query", "content": "Explain a programming concept."})},
    {"role": "user", "content": "Summarize the provided document about [topic]."},
    {"role": "assistant", "content": json.dumps({"action": "knowledge_query", "content": "Summarize the provided document about [topic]."})},
    {"role": "user", "content": "Give me a synopsis of the book titled [book title]."},
    {"role": "assistant", "content": json.dumps({"action": "knowledge_query", "content": "synopsis of the book titled [book title]"})},
    {"role": "user", "content": "What is [technical term] in the context of [field]?"},
    {"role": "assistant", "content": json.dumps({"action": "knowledge_query", "content": "What is [technical term] in the context of [field]?"})},
    {"role": "user", "content": "Explain a programming concept."},
    {"role": "assistant", "content": json.dumps({"action": "knowledge_query", "content": "Explain a programming concept."})},
    {"role": "user", "content": "Summarize this PDF."},
    {"role": "assistant", "content": json.dumps({"action": "knowledge_query", "content": "Summarize this PDF."})},
    {"role": "user", "content": "cd to Downloads"},
    {"role": "assistant", "content": json.dumps({"action": "command", "content": "cd ~/Downloads"})},
    {"role": "user", "content": "List everything in current directory."},
    {"role": "assistant", "content": json.dumps({"action": "command", "content": "ls -a"})},
    {"role": "user", "content": "Show me disk usage."},
    {"role": "assistant", "content": json.dumps({"action": "command", "content": "df -h"})},
    {"role": "user", "content": "cat /etc/hosts"},
    {"role": "assistant", "content": json.dumps({"action": "command", "content": "cat /etc/hosts"})},
    {"role": "user", "content": "ls my home dir"},
    {"role": "assistant", "content": json.dumps({"action": "command", "content": "ls $HOME"})},
    {"role": "user", "content": "list contents of my home directory"},
    {"role": "assistant", "content": json.dumps({"action": "command", "content": "ls -a $HOME"})},
    {"role": "user", "content": "What preferences have I saved?"},
    {"role": "assistant", "content": json.dumps({"action": "retrieve_data", "content": "show preferences"})},
    {"role": "user", "content": "What have I asked you before?"},
    {"role": "assistant", "content": json.dumps({"action": "retrieve_data", "content": "interaction history"})},
    {"role": "user", "content": "Remember that I prefer dark mode."},
    {"role": "assistant", "content": json.dumps({"action": "store_data", "content": "I prefer dark mode"})},
    {"role": "user", "content": "Store this fact: I use zsh."},
    {"role": "assistant", "content": json.dumps({"action": "store_data", "content": "I use zsh"})},
    {"role": "user", "content": "How's the system running?"},
    {"role": "assistant", "content": json.dumps({"action": "system_status", "content": "system running status"})},
    {"role": "user", "content": "kaia status"},
    {"role": "assistant", "content": json.dumps({"action": "system_status", "content": "kaia status"})},
    {"role": "user", "content": "Who are you?"},
    {"role": "assistant", "content": json.dumps({"action": "get_persona_content", "content": "Who are you?"})},
    {"role": "user", "content": "What can you do?"},
    {"role": "assistant", "content": json.dumps({"action": "get_persona_content", "content": "What can you do?"})},
    {"role": "user", "content": "Hey there."},
    {"role": "assistant", "content": json.dumps({"action": "chat", "content": "Hey there."})},
    {"role": "user", "content": "How’s your day?"},
    {"role": "assistant", "content": json.dumps({"action": "chat", "content": "How’s your day?"})},
    {"role": "user", "content": "run mp4-to-gif.sh"},
    {"role": "assistant", "content": json.dumps({"action": "run_script", "content": "mp4-to-gif.sh"})},
    {"role": "user", "content": "execute cleanup.py"},
    {"role": "assistant", "content": json.dumps({"action": "run_script", "content": "cleanup.py"})},

    {"role": "user", "content": "refresh your knowledge base"},
    {"role": "assistant", "content": json.dumps({"action": "rebuild_index", "content": "refresh knowledge"})},
]


# Command Generation System Prompt
COMMAND_GENERATION_SYSTEM_PROMPT = """
You are a specialized AI that converts a user's request into a single, raw Linux shell command.
- Your ONLY output should be the command itself.
- Do NOT add any explanation, formatting, or conversational text.
- Do NOT output more than one command.
- Use appropriate flags for common tasks (e.g., `ls -a` for hidden files, `df -h` for human-readable sizes).
- Example: If the user says "list all files, including the hidden ones", you should output "ls -a".
"""

# Whitelisted Safe Commands
SAFE_COMMAND_ALLOWLIST = [
    "ls", "cd", "pwd", "echo", "cat", "date", "df", "ps", "find", "grep",
    "pacman", "systemctl", "ip", "nmcli", "plasmashell", "kquitapp5",
    "kstart5", "systemsettings5", "mount", "umount", "lsusb", "lscpu",
    "free", "lsblk", "journalctl"
]



# Whitelisted Scripts for Direct Execution (from user's home directory)
SCRIPT_ALLOWLIST = [
    "mp4-to-gif.sh",
    "activate_kaia_env.sh",
    "free-space.sh",
    "music.sh",
    "restart_speech_dispatcher.sh",
    "backup_home.sh",
    "bpytop.sh",
    "epub-to-md.sh",
    "fastfetch-lolcat.sh",
    "find-file.sh",
    "update-system.sh"
]

# Services the Policy Gate may restart. Single source of truth: this list was
# previously duplicated in security/policy_gate.py, security/host_executor.py and
# the LLM prompt in core/kaia_cli.py, so the three could drift apart -- and an
# allowlist that disagrees with itself is not an allowlist.
# NOTE: "nginx" is retained for compatibility but is not installed on the current
# host; drop it if you never intend to run it. Keep this list minimal.
SERVICE_RESTART_ALLOWLIST = ["nginx", "postgresql", "ollama"]

# Dedicated nftables table for Kaia's IP blocks. Deliberately NOT ufw's own
# "ip filter" table: rules written there are silently discarded by `ufw reload`,
# so a block could disappear without any signal. A separate table at a higher
# hook priority survives ufw reloads and is trivial to audit or flush.
NFT_BLOCK_TABLE = "kaia_block"
NFT_BLOCK_CHAIN = "input"
NFT_BLOCK_OUTPUT_CHAIN = "output"
NFT_BLOCK_PRIORITY = -10

# --- Integrity baseline -------------------------------------------------------
# Tamper detection previously computed its baseline hashes from disk at startup,
# which means a modification made while the daemon is stopped simply BECOMES the
# new baseline and is never reported. An attacker who can write a file can also
# restart a service. A trusted baseline, written deliberately by an operator and
# owned by root, closes that: startup compares against the recorded state rather
# than against whatever happens to be on disk.
#
# Generate/refresh after legitimate changes:  sudo ./scripts/kaia-baseline.sh
TRUSTED_BASELINE_PATH = str(STATE_DIR / "baseline.sha256")

# Circuit breaker. Latching already prevents one unchanged file from re-firing,
# but several files changing in sequence could still trigger a burst. Cap the
# number of lockdowns in a rolling window so an operator retains a usable
# network to investigate with.
LOCKDOWN_MAX_PER_WINDOW = 3
LOCKDOWN_WINDOW_SECONDS = 3600

# Monitor-only mode. Detect and log, but never trigger lockdown. Intended for
# tuning and for working on the project; it disables an active security control,
# so it is opt-in via the environment and logged loudly at startup.
TAMPER_ENFORCE = os.environ.get("KAIA_TAMPER_ENFORCE", "1").strip().lower() not in ("0", "false", "no")

# Security Subsystem Configuration
# Both live in STATE_DIR (see above): /var/lib/kaia in production, the in-repo
# storage/security/ when running unprivileged.
SECURITY_DB_PATH = str(STATE_DIR / "security_events.db")
FIM_DB_PATH = str(STATE_DIR / "fim_audit.db")
AUDIT_LOG_PATH = str(STATE_DIR / "audit_ledger.json")
# Published by the Policy Gate (security/control_health.py), read by the HUD and
# scripts/kaia_health_check.py.
CONTROL_HEALTH_PATH = str(STATE_DIR / "control_health.json")
POLICY_GATE_SOCKET = "/run/kaiacord/policy_gate.sock"
POLICY_GATE_SOCKET_FALLBACK = str(
    Path("/tmp") / f"kaia-policy-gate-{os.getuid()}" / "policy_gate.sock"
)
DISCOVERY_INTERFACE = "auto"
ASSETS_DB_PATH = str(THREAT_INTEL_DIR / "assets.db")
GEOIP_DB_PATH = str(THREAT_INTEL_DIR / "geoip" / "GeoLite2-City.mmdb")
YARA_RULES_DIR = str(THREAT_INTEL_DIR / "rules")
try:
    CAPABILITY_TOKEN_SECRET = os.environ["KAIA_CAPABILITY_TOKEN_SECRET"]
except KeyError:
    import sys
    print("FATAL: KAIA_CAPABILITY_TOKEN_SECRET environment variable not set.", file=sys.stderr)
    sys.exit(1)
WORKSPACE_DIR = str(BASE_DIR)

# Restrictiveness Lattice Configuration
LATTICE_LEVELS = ["none", "namespace", "sandbox-exec", "bwrap", "gvisor", "firecracker", "auto"]
GLOBAL_LATTICE_LEVEL = "bwrap"
WORKSPACE_LATTICE_LEVEL = "none"

GLOBAL_PERMISSIONS = {"diagnostics", "block_ip", "unblock_ip", "restart_service", "write_file", "run_script", "add_rule"}
WORKSPACE_PERMISSIONS = {"diagnostics", "block_ip", "unblock_ip", "restart_service", "write_file", "run_script", "add_rule"}

# cgroup resource ceilings
CGROUP_CPU_QUOTA = "25%"
CGROUP_MEMORY_MAX = "2G"
CGROUP_TASKS_MAX = 128
CGROUP_IO_WEIGHT = 50

# Service restart frequency threshold policies
RESTART_MAX_FREQUENCY_COUNT = 3
RESTART_MAX_FREQUENCY_WINDOW_SECONDS = 300


