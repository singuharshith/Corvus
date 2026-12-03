"""Generate the P8 result bundle."""

from eval.ablation import run_ablation
from eval.scale_bench import run_scale_benchmark
from eval.redteam import run_redteam
from eval.vlm_compare import run as run_vlm


def main() -> None:
    print("ablation:", run_ablation())
    print("scale:", run_scale_benchmark())
    print("redteam:", run_redteam())
    print("vlm:", run_vlm())


if __name__ == "__main__":
    main()
