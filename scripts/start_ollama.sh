#!/usr/bin/env bash
set -euo pipefail

# Optymalizacja serwera Ollama pod kątem niskich opóźnień (Real-Time Voice AI):
# - OLLAMA_FLASH_ATTENTION=1 : przyspiesza prefill oraz oszczędza pamięć VRAM
# - OLLAMA_KV_CACHE_TYPE=q8_0: kwantyzacja KV-cache (mniejszy narzut pamięci, szybki odczyt)
# - OLLAMA_KEEP_ALIVE=-1     : model pozostaje przypięty w VRAM bez wyładowywania (brak cold start)
# - OLLAMA_NUM_PARALLEL=2    : ograniczenie współbieżności chroni opóźnienie p95

export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NUM_PARALLEL=2
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"

echo "Uruchamianie Ollama z optymalizacjami real-time:"
echo "  OLLAMA_HOST=${OLLAMA_HOST}"
echo "  OLLAMA_FLASH_ATTENTION=${OLLAMA_FLASH_ATTENTION}"
echo "  OLLAMA_KV_CACHE_TYPE=${OLLAMA_KV_CACHE_TYPE}"
echo "  OLLAMA_KEEP_ALIVE=${OLLAMA_KEEP_ALIVE}"

exec ollama serve
