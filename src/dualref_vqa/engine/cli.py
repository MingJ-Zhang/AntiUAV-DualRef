"""Command-line entry point for verifying DualRef-VQA structural guarantees."""

import json

from dualref_vqa.engine.audit import verify_arr_antisymmetry, verify_kca_coverage


def main() -> None:
    report = {
        "arr_antisymmetry": verify_arr_antisymmetry(),
        "kca_coverage": verify_kca_coverage(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
