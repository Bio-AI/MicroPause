#!/usr/bin/env python3

import os

import codex_train_cnn201_strict500_frozen_seed42_v1 as pipeline


def main():
    model_seed = int(os.environ["CNN_MODEL_SEED"])
    if model_seed not in {1, 2}:
        raise ValueError(f"Expected CNN_MODEL_SEED 1 or 2, got {model_seed}")

    pipeline.MODEL_SEED = model_seed
    pipeline.OUTDIR = (
        pipeline.BASE
        / f"results/model_cnn/seqonly201_strict500_seed{model_seed}_v1"
    )
    pipeline.main()


if __name__ == "__main__":
    main()
