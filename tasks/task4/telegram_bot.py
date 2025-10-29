#!/usr/bin/env python3
import argparse
import json
import os
import sys
import logging
from types import SimpleNamespace
from typing import List, Dict, Any

from telegram import Update
from telegram.ext import ApplicationBuilder, ContextTypes, CommandHandler, MessageHandler, filters

# Ensure project root on sys.path so that `tasks` can be imported even when run by absolute path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# We reuse the RAG pipeline from rag_repl
from tasks.task4 import rag_repl as rag

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def build_args(index_dir: str, model: str, top_k: int, llm_model: str, pre_guard: int, post_guard: int) -> SimpleNamespace:
    return SimpleNamespace(
        index_dir=index_dir,
        model=model,
        top_k=top_k,
        llm_model=llm_model,
        pre_guard=pre_guard,
        post_guard=post_guard,
        log_file="",
        query="",
    )


class RagTelegramBot:
    def __init__(self, token: str, index_dir: str, model: str, top_k: int, llm_model: str, pre_guard: int, post_guard: int):
        self.token = token
        self.args_proto = build_args(index_dir, model, top_k, llm_model, pre_guard, post_guard)

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        logging.info("/start from %s", update.effective_user.id if update.effective_user else "unknown")
        await update.message.reply_text(
            "Привет! Я RAG‑бот. Пришли вопрос — отвечу по базе знаний."
        )

    async def help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(
            "Просто отправь текстовый вопрос. Я отвечу с опорой на индекс."
        )

    async def handle(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        text = (update.message.text or "").strip()
        logging.info("message from %s: %s", update.effective_user.id if update.effective_user else "unknown", text)
        if not text:
            return
        # clone args
        args = SimpleNamespace(**self.args_proto.__dict__)
        args.query = text
        try:
            result = rag.run_once(args)
        except Exception as e:
            logging.exception("rag error")
            await update.message.reply_text(f"Ошибка: {e}")
            return

        answer = result.get("answer", "")
        chunks: List[Dict[str, Any]] = result.get("chunks", [])
        sources_lines = []
        for c in chunks[:5]:
            sources_lines.append(f"- {os.path.basename(c.get('source',''))}#{c.get('chunk_index',0)} (score={c.get('score',0):.3f})")
        sources = "\n".join(sources_lines) if sources_lines else "(нет источников)"
        msg = f"{answer}\n\nИсточники:\n{sources}"
        if len(msg) > 3900:
            msg = msg[:3900] + "…"
        await update.message.reply_text(msg)

    def run(self) -> None:
        logging.info("Starting bot polling...")
        app = ApplicationBuilder().token(self.token).build()
        app.add_handler(CommandHandler("start", self.start))
        app.add_handler(CommandHandler("help", self.help))
        app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), self.handle))
        app.run_polling(allowed_updates=Update.ALL_TYPES)


def main():
    parser = argparse.ArgumentParser(description="Telegram bot for RAG")
    parser.add_argument("--token", default=os.getenv("TELEGRAM_BOT_TOKEN", ""))
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--pre-guard", type=int, default=1)
    parser.add_argument("--post-guard", type=int, default=1)
    args = parser.parse_args()

    if not args.token:
        raise SystemExit("TELEGRAM_BOT_TOKEN не задан (передайте --token или переменную окружения)")

    bot = RagTelegramBot(
        token=args.token,
        index_dir=args.index_dir,
        model=args.model,
        top_k=args.top_k,
        llm_model=args.llm_model,
        pre_guard=args.pre_guard,
        post_guard=args.post_guard,
    )
    bot.run()


if __name__ == "__main__":
    main()
