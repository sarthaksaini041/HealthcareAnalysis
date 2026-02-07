import os
import shutil

from utils import ensure_parent_dir, load_params, setup_logger

logger = setup_logger("data_ingestion")


def main() -> None:
    params = load_params()
    source_path = params["data"]["source_path"]
    ingested_path = params["data"]["ingested_path"]

    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Dataset not found: {source_path}")

    ensure_parent_dir(ingested_path)
    shutil.copyfile(source_path, ingested_path)
    logger.info("Copied dataset from %s to %s", source_path, ingested_path)


if __name__ == "__main__":
    main()
