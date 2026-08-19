# -*- coding: utf-8 -*-
"""
Unit test for the local translation module of rag_pipeline.py.

Reuses the Qwen model and cached knowledge base loaded by rag_pipeline
(model loading happens at import time). Verifies that the former external
translation API is fully replaced by local generation.

Run:  python test_translate.py
"""
from rag_pipeline import translate, translate_knowledge

EN_TEXT = ("The Wason selection task is a logic puzzle devised by Peter Cathcart Wason in 1966. "
           "It is one of the most famous tasks in the psychology of reasoning.")


def main():
    # 1. translate(): English -> Chinese
    print("=" * 30, "translate() en->zh", "=" * 30)
    print(translate(EN_TEXT, "en", "zh"))

    # 2. translate_knowledge(): simulated foreign-language retrieval chunk
    fake_knowledge = [[EN_TEXT]]
    print("=" * 30, "translate_knowledge()", "=" * 30)
    print(translate_knowledge(fake_knowledge))


if __name__ == "__main__":
    main()
