import json
import re
import sys
import time
import platform
import subprocess
import threading
from pathlib import Path
from datetime import datetime

import psutil
import requests


# ============================================================
# CONFIG
# ============================================================

PROMPT_FILE = Path("report_generation_promt.txt")

OLLAMA_URL = "http://localhost:11434/api/generate"

OUTPUT_BASE_DIR = Path("generated_reports")

TEMPERATURE = 0.0
TOP_P = 1.0

TIMEOUT_SECONDS = 7200

RESOURCE_MONITOR_INTERVAL_SECONDS = 2

# Keep model loaded after generation?
# 0 = unload after generation, better for clean comparison between models.
# "10m" = keep loaded for faster repeated runs.
KEEP_ALIVE = 0

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def read_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def get_arguments():
    """
    Usage:
    python generate_report.py qwen3.6:35b 1 16000
    """

    if len(sys.argv) != 4:
        print("=" * 80)
        print("USAGE")
        print("=" * 80)
        print("python generate_report.py <model_name> <transcript_number> <num_predict>")
        print()
        print("Examples:")
        print("python generate_report.py qwen3.6:35b 1 16000")
        print("python generate_report.py gemma4:31b 2 12000")
        print("python generate_report.py llama4:16x17b 5 20000")
        print("=" * 80)
        sys.exit(1)

    model_name = sys.argv[1].strip()
    transcript_number = sys.argv[2].strip()
    num_predict = sys.argv[3].strip()

    if not transcript_number.isdigit():
        print("ERROR: transcript number must be a number.")
        sys.exit(1)

    if not num_predict.isdigit():
        print("ERROR: num_predict must be a number.")
        sys.exit(1)

    transcript_file = Path(f"transcripts/t{transcript_number}.txt")

    return (
        model_name,
        transcript_number,
        transcript_file,
        int(num_predict),
    )


def estimate_tokens(text: str) -> int:
    """
    Rough token estimate for Uzbek/Russian/English mixed text.
    This is intentionally conservative.
    """
    return max(1, len(text) // 3)


def round_context_size(required_tokens: int) -> int:
    """
    Round up to common practical context sizes.
    """
    sizes = [
        8192,
        16384,
        32768,
        65536,
        131072,
        262144,
        524288,
        1048576,
    ]

    for size in sizes:
        if required_tokens <= size:
            return size

    return sizes[-1]


def choose_num_ctx(model_name: str, final_prompt: str, num_predict: int) -> int:
    prompt_tokens = estimate_tokens(final_prompt)
    safety_margin = 2048

    required_tokens = prompt_tokens + num_predict + safety_margin
    selected_ctx = round_context_size(required_tokens)

    return selected_ctx


def contains_cyrillic(text: str) -> bool:
    return bool(re.search(r"[\u0400-\u04FF]", text))


def contains_obvious_english_report_words(text: str) -> bool:
    english_words = [
        "summary",
        "meeting",
        "report",
        "conclusion",
        "recommendation",
        "section",
        "analysis",
        "government",
        "transcript",
        "issue",
        "problem",
        "task",
        "action",
        "executive",
        "introduction",
    ]

    text_lower = text.lower()
    return any(word in text_lower for word in english_words)


def format_duration(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remaining_seconds = int(seconds % 60)

    if hours > 0:
        return f"{hours} h {minutes} min {remaining_seconds} sec"

    return f"{minutes} min {remaining_seconds} sec"


def bytes_to_gb(value: float) -> float:
    return value / (1024 ** 3)


def run_command(command):
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )

        if result.returncode != 0:
            return None

        return result.stdout.strip()

    except Exception:
        return None


def parse_float(value):
    try:
        cleaned = str(value).strip().replace("[Not Supported]", "").replace("N/A", "")
        if cleaned == "":
            return 0.0
        return float(cleaned)
    except Exception:
        return 0.0


def get_cpu_name() -> str:
    cpu_name = run_command([
        "bash",
        "-lc",
        "lscpu | grep 'Model name' | sed 's/Model name:[[:space:]]*//'"
    ])

    if cpu_name:
        return cpu_name

    return platform.processor() or "Unknown CPU"


def get_gpu_snapshot():
    """
    NVIDIA GPU metrics through nvidia-smi.
    On Mac Apple GPU this returns None.
    On DGX Spark it should work if nvidia-smi is installed.
    """

    output = run_command([
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits"
    ])

    if not output:
        return None

    first_line = output.splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]

    if len(parts) < 5:
        return None

    return {
        "gpu_name": parts[0],
        "gpu_memory_total_mb": parse_float(parts[1]),
        "gpu_memory_used_mb": parse_float(parts[2]),
        "gpu_util_percent": parse_float(parts[3]),
        "gpu_power_watts": parse_float(parts[4]),
    }


def get_system_snapshot():
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage("/")

    gpu = get_gpu_snapshot()

    snapshot = {
        "os": platform.platform(),
        "cpu_name": get_cpu_name(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": bytes_to_gb(memory.total),
        "ram_used_gb": bytes_to_gb(memory.used),
        "ram_available_gb": bytes_to_gb(memory.available),
        "ram_used_percent": memory.percent,
        "disk_total_gb": bytes_to_gb(disk.total),
        "disk_used_gb": bytes_to_gb(disk.used),
        "disk_free_gb": bytes_to_gb(disk.free),
    }

    if gpu:
        snapshot.update(gpu)
    else:
        snapshot.update({
            "gpu_name": "N/A",
            "gpu_memory_total_mb": 0,
            "gpu_memory_used_mb": 0,
            "gpu_util_percent": 0,
            "gpu_power_watts": 0,
        })

    return snapshot


def start_resource_monitor(stop_event, samples):
    """
    System-level CPU/RAM/GPU monitoring during generation.
    Useful for comparing models on the same machine.
    """

    psutil.cpu_percent(interval=None)

    while not stop_event.is_set():
        memory = psutil.virtual_memory()
        cpu_percent = psutil.cpu_percent(interval=None)
        gpu = get_gpu_snapshot()

        sample = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "cpu_percent": cpu_percent,
            "ram_used_gb": bytes_to_gb(memory.used),
            "ram_used_percent": memory.percent,
            "gpu_memory_used_mb": 0,
            "gpu_util_percent": 0,
            "gpu_power_watts": 0,
        }

        if gpu:
            sample["gpu_memory_used_mb"] = gpu["gpu_memory_used_mb"]
            sample["gpu_util_percent"] = gpu["gpu_util_percent"]
            sample["gpu_power_watts"] = gpu["gpu_power_watts"]

        samples.append(sample)

        time.sleep(RESOURCE_MONITOR_INTERVAL_SECONDS)


def summarize_resource_samples(samples):
    if not samples:
        return {
            "avg_cpu_percent": 0,
            "peak_cpu_percent": 0,
            "avg_ram_used_gb": 0,
            "peak_ram_used_gb": 0,
            "avg_gpu_memory_used_mb": 0,
            "peak_gpu_memory_used_mb": 0,
            "avg_gpu_util_percent": 0,
            "peak_gpu_util_percent": 0,
            "avg_gpu_power_watts": 0,
            "peak_gpu_power_watts": 0,
        }

    def avg(key):
        return sum(s[key] for s in samples) / len(samples)

    def peak(key):
        return max(s[key] for s in samples)

    return {
        "avg_cpu_percent": avg("cpu_percent"),
        "peak_cpu_percent": peak("cpu_percent"),
        "avg_ram_used_gb": avg("ram_used_gb"),
        "peak_ram_used_gb": peak("ram_used_gb"),
        "avg_gpu_memory_used_mb": avg("gpu_memory_used_mb"),
        "peak_gpu_memory_used_mb": peak("gpu_memory_used_mb"),
        "avg_gpu_util_percent": avg("gpu_util_percent"),
        "peak_gpu_util_percent": peak("gpu_util_percent"),
        "avg_gpu_power_watts": avg("gpu_power_watts"),
        "peak_gpu_power_watts": peak("gpu_power_watts"),
    }


def build_final_prompt(main_instruction: str, transcript: str) -> str:
    return f"""
ENG MUHIM BUYRUQ:
Yakuniy javob FAQAT o'zbek tilida, FAQAT lotin yozuvida bo'lishi shart.

Bu qoida barcha boshqa ko'rsatmalardan ustun turadi.

QAT'IY TAQIQLANADI:
Ingliz tilida javob yozish taqiqlanadi.
Rus tilida javob yozish taqiqlanadi.
Kirill yozuvidan foydalanish taqiqlanadi.
Markdown ishlatish taqiqlanadi.
Bullet belgilar ishlatish taqiqlanadi.
Model izohi yoki tushuntirish yozish taqiqlanadi.
Transkriptda yo'q fakt qo'shish taqiqlanadi.

Agar transkriptda ruscha, inglizcha yoki boshqa tildagi gaplar bo'lsa, ularning mazmunini o'zbek lotin yozuvida, rasmiy davlat tahliliy uslubida bayon qil.

ASOSIY YO'RIQNOMA:
Quyidagi yo'riqnomani to'liq bajaring.

===== ASOSIY YO'RIQNOMA BOSHLANDI =====
{main_instruction}
===== ASOSIY YO'RIQNOMA TUGADI =====

ASOSIY TRANSKRIPT:
Quyidagi transkript yakuniy hisobot uchun yagona fakt manbasi hisoblanadi.

Barcha muammolar, takliflar, xulosalar va chora-tadbirlar faqat shu transkript mazmuniga asoslanishi shart.

===== TRANSKRIPT BOSHLANDI =====
{transcript}
===== TRANSKRIPT TUGADI =====

YAKUNIY TOPSHIRIQ:

Endi yuqoridagi transkript asosida to'liq, rasmiy, Vazirlar Mahkamasi darajasidagi tahliliy hisobot yozing.

Yakuniy javobda faqat hisobot matni bo'lsin.
Hech qanday izoh yozmang.
Hech qanday kirish tushuntirishi yozmang.
Hech qanday inglizcha sarlavha yozmang.
Faqat o'zbek lotin yozuvida yozing.
""".strip()


# ============================================================
# MAIN
# ============================================================

def main():
    model_name, transcript_number, transcript_file, num_predict = get_arguments()

    output_dir = OUTPUT_BASE_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"r{transcript_number}.txt"

    print("=" * 80)
    print("REPORT GENERATION STARTING")
    print("=" * 80)
    print(f"Model: {model_name}")
    print(f"Prompt file: {PROMPT_FILE}")
    print(f"Transcript file: {transcript_file}")
    print(f"Output file: {output_file}")
    print("=" * 80)
    print()

    try:
        main_instruction = read_text(PROMPT_FILE)
        transcript = read_text(transcript_file)

    except Exception as e:
        print("=" * 80)
        print("ERROR WHILE READING FILES")
        print("=" * 80)
        print(e)
        sys.exit(1)

    final_prompt = build_final_prompt(
        main_instruction=main_instruction,
        transcript=transcript,
    )

    estimated_prompt_tokens = estimate_tokens(final_prompt)

    num_ctx = choose_num_ctx(
        model_name=model_name,
        final_prompt=final_prompt,
        num_predict=num_predict,
    )

    required_estimated_tokens = estimated_prompt_tokens + num_predict + 2048

    print(f"Estimated prompt characters: {len(final_prompt)}")
    print(f"Estimated prompt tokens: {estimated_prompt_tokens}")
    print(f"Selected context size: {num_ctx}")
    print(f"Max output tokens: {num_predict}")
    print()

    payload = {
        "model": model_name,
        "prompt": final_prompt,
        "stream": True,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }

    full_response = ""

    system_before = get_system_snapshot()

    start_datetime = datetime.now()
    start_perf = time.perf_counter()
    start_time_text = start_datetime.strftime("%Y-%m-%d %H:%M:%S")

    resource_samples = []
    stop_monitor = threading.Event()
    monitor_thread = threading.Thread(
        target=start_resource_monitor,
        args=(stop_monitor, resource_samples),
        daemon=True,
    )

    monitor_thread.start()

    try:
        with requests.post(
            OLLAMA_URL,
            json=payload,
            stream=True,
            timeout=TIMEOUT_SECONDS,
        ) as response:

            response.raise_for_status()

            with output_file.open("w", encoding="utf-8") as f:

                for line in response.iter_lines():
                    if not line:
                        continue

                    data = json.loads(line.decode("utf-8"))
                    chunk = data.get("response", "")

                    if chunk:
                        print(chunk, end="", flush=True)
                        f.write(chunk)
                        f.flush()
                        full_response += chunk

                    if data.get("done", False):
                        break

        finish_datetime = datetime.now()
        finish_perf = time.perf_counter()

    except requests.exceptions.ConnectionError:
        stop_monitor.set()
        monitor_thread.join(timeout=5)

        print("ERROR: Could not connect to Ollama server.")
        print("Run this first:")
        print("ollama serve")
        sys.exit(1)

    except requests.exceptions.HTTPError as e:
        stop_monitor.set()
        monitor_thread.join(timeout=5)

        print(f"Ollama HTTP error: {e}")
        sys.exit(1)

    except Exception as e:
        stop_monitor.set()
        monitor_thread.join(timeout=5)

        print()
        print("=" * 80)
        print("ERROR DURING GENERATION")
        print("=" * 80)
        print(e)
        sys.exit(1)

    stop_monitor.set()
    monitor_thread.join(timeout=5)

    system_after = get_system_snapshot()
    resource_summary = summarize_resource_samples(resource_samples)

    finish_time_text = finish_datetime.strftime("%Y-%m-%d %H:%M:%S")
    duration_seconds = finish_perf - start_perf
    duration_text = format_duration(duration_seconds)

    generated_characters = len(full_response)
    characters_per_second = generated_characters / duration_seconds if duration_seconds > 0 else 0

    cyrillic_warning = contains_cyrillic(full_response)
    english_warning = contains_obvious_english_report_words(full_response)

    technical_footer = f"""


============================================================
GENERATION INFO
============================================================
Model: {model_name}
Transcript: {transcript_file}

Start time: {start_time_text}
Finish time: {finish_time_text}
Total generation time: {duration_text}

Generated characters: {generated_characters}
Characters per second: {characters_per_second:.2f}

PROMPT / CONTEXT INFO
Prompt characters: {len(final_prompt)}
Estimated prompt tokens: {estimated_prompt_tokens}
Selected context size: {num_ctx}
Max output tokens: {num_predict}

COMPUTE / HARDWARE INFO
OS: {system_before['os']}
CPU: {system_before['cpu_name']}
CPU physical cores: {system_before['cpu_physical_cores']}
CPU logical cores: {system_before['cpu_logical_cores']}
RAM total: {system_before['ram_total_gb']:.2f} GB
Disk total: {system_before['disk_total_gb']:.2f} GB
Disk free before run: {system_before['disk_free_gb']:.2f} GB
GPU: {system_before['gpu_name']}
GPU memory total: {system_before['gpu_memory_total_mb']:.0f} MB

RESOURCE USAGE DURING GENERATION
RAM used before run: {system_before['ram_used_gb']:.2f} GB
RAM used after run: {system_after['ram_used_gb']:.2f} GB
Average RAM used during run: {resource_summary['avg_ram_used_gb']:.2f} GB
Peak RAM used during run: {resource_summary['peak_ram_used_gb']:.2f} GB

GPU memory used before run: {system_before['gpu_memory_used_mb']:.0f} MB
GPU memory used after run: {system_after['gpu_memory_used_mb']:.0f} MB
Average GPU memory used during run: {resource_summary['avg_gpu_memory_used_mb']:.0f} MB
Peak GPU memory used during run: {resource_summary['peak_gpu_memory_used_mb']:.0f} MB

Average CPU usage during run: {resource_summary['avg_cpu_percent']:.2f}%
Peak CPU usage during run: {resource_summary['peak_cpu_percent']:.2f}%

Average GPU usage during run: {resource_summary['avg_gpu_util_percent']:.2f}%
Peak GPU usage during run: {resource_summary['peak_gpu_util_percent']:.2f}%

Average GPU power during run: {resource_summary['avg_gpu_power_watts']:.2f} W
Peak GPU power during run: {resource_summary['peak_gpu_power_watts']:.2f} W

OLLAMA SETTINGS
Temperature: {TEMPERATURE}
Top P: {TOP_P}
Keep alive: {KEEP_ALIVE}

QUALITY WARNINGS
Cyrillic detected: {cyrillic_warning}
Possible English report words detected: {english_warning}
"""

    with output_file.open("a", encoding="utf-8") as f:
        f.write(technical_footer)

    print(technical_footer)

    print("=" * 80)
    print("GENERATION FINISHED")
    print("=" * 80)

    if cyrillic_warning:
        print()
        print("WARNING: Cyrillic characters detected.")

    if english_warning:
        print()
        print("WARNING: Possible English report words detected.")

    print()
    print(f"Saved report: {output_file}")
    print("Done.")


if __name__ == "__main__":
    main()