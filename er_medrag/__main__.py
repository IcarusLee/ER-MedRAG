import argparse

from .corpus import ensure_corpus
from .data import SFT, build_index
from .training import prepare_sft, train


def main():
    parser = argparse.ArgumentParser(description="ER-MedRAG 课程复现")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="构建索引与训练样本")
    commands.add_parser("train", help="在本机训练 4-bit LoRA 适配器")
    commands.add_parser("train-respondent", help="训练本地答题 LoRA，先监督微调再用 GRPO 优化")
    web = commands.add_parser("serve", help="启动本地网页")
    web.add_argument("--port", type=int, default=8000)
    verify = commands.add_parser("check", help="运行三道演示题")
    mode = verify.add_mutually_exclusive_group()
    mode.add_argument("--retrieval-only", action="store_true", help="仅检查检索")
    mode.add_argument("--local", action="store_true", help="检查检索和本地抽取")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            ensure_corpus()
            print(f"已索引 {build_index()} 篇摘要")
            prepare_sft()
        elif args.command == "train":
            if not (SFT / "train.jsonl").is_file():
                prepare_sft()
            train()
        elif args.command == "train-respondent":
            from .respondent_training import train_respondent

            train_respondent()
        elif args.command == "serve":
            from .server import serve

            serve(args.port)
        else:
            from .check import check

            check(retrieval_only=args.retrieval_only, local=args.local)
    except (FileNotFoundError, OSError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
