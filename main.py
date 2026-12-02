from pathlib import Path
import random
import re
import shutil
from PIL import Image, ImageOps

#these are for splitting the regular images

reg_img_dir = Path("data/raw/ip102_images")
files_dir = Path("data/raw/training_split")
output_split_all = Path("data/processed/split_all")
class_file = Path("data/raw/classes.txt")



#these are for splitting th gwss images
gwss_dir = Path("data/raw/GWSS Images")


train_ratio = 0.70
val_ratio = 0.15
test_ratio = 0.15

random_seed = 42

image_ext = {".jpeg", ".jpg"}

#these are for making the datasets for the GAN

classifer = Path("data/processed/split_all/train")
broad = Path("data/processed/stylegan/broad_insects")

gwss = "gwss"


def split_images():
    if not gwss_dir.is_dir():
        raise FileNotFoundError(
            f"Could not find the source folder: {gwss_dir.resolve()}"
        )

    # Avoid mixing a new split with files from an older run.
    if output_split_all.exists():
        raise FileExistsError(
            f"Output folder already exists: {output_split_all.resolve()}\n"
            "Choose a new output folder or remove the old one before rerunning."
        )

    # Find images in the source folder and any subfolders.
    images = sorted(
        path
        for path in gwss_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in image_ext
    )

    if not images:
        raise ValueError(f"No images found in {gwss_dir.resolve()}")

    random.Random(random_seed).shuffle(images)

    total = len(images)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:],
    }

    for split_name, split_images in splits.items():
        split_dir = output_split_all / split_name / "gwss"
        split_dir.mkdir(parents=True, exist_ok=True)

        for image_path in split_images:
            # Preserve any source subfolders so filenames do not collide.
            relative_path = image_path.relative_to(gwss_dir)
            destination = split_dir / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)

            # Copy the image; leave the original in place.
            shutil.copy2(image_path, destination)

        print(f"{split_name}: {len(split_images)} images")


def safe_folder_name(name):
    name = name.strip()
    #replace characters that can cause problems in file paths.
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    #replace spaces with underscores.
    name = re.sub(r"\s+", "_", name)

    if not name:
        raise ValueError("A class name is empty after cleaning.")

    return name


def load_classes(classes_file):
    if not classes_file.is_file():
        raise FileNotFoundError(
            f"Could not find classes file: {classes_file.resolve()}"
        )

    classes = {}

    with classes_file.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            # Split once: class number first, then the full class name.
            parts = line.split(maxsplit=1)

            if len(parts) != 2:
                raise ValueError(
                    f"Invalid line {line_number} in {classes_file}: {line!r}\n"
                    "Expected: class_number class_name"
                )

            class_number_text, class_name = parts

            try:
                class_number = int(class_number_text) - 1
            except ValueError as error:
                raise ValueError(
                    f"Invalid class number on line {line_number} "
                    f"in {classes_file}: {class_number_text!r}"
                ) from error

            if class_number in classes:
                raise ValueError(
                    f"Class number {class_number} appears more than once."
                )

            # Including the number prevents different class names from
            # accidentally becoming the same folder name after cleaning.
            folder_name = f"{safe_folder_name(class_name)}"
            classes[class_number] = folder_name

    if not classes:
        raise ValueError(f"No classes found in {classes_file}")

    return classes


def read_split_file(split_file):

    if not split_file.is_file():
        raise FileNotFoundError(
            f"Could not find split file: {split_file.resolve()}"
        )

    entries = []

    with split_file.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            # Split from the right so image paths may contain spaces.
            parts = line.rsplit(maxsplit=1)

            if len(parts) != 2:
                raise ValueError(
                    f"Invalid line {line_number} in {split_file}: {line!r}\n"
                    "Expected: image_filename class_number"
                )

            image_name, class_number_text = parts

            try:
                class_number = int(class_number_text)
            except ValueError as error:
                raise ValueError(
                    f"Invalid class number on line {line_number} "
                    f"in {split_file}: {class_number_text!r}"
                ) from error

            entries.append((image_name, class_number))

    return entries

def organize_dataset():
    if not reg_img_dir.is_dir():
        raise FileNotFoundError(
            f"Could not find images folder: {reg_img_dir.resolve()}"
        )


    classes = load_classes(class_file)

    split_files = {
        "train": files_dir / "train.txt",
        "validation": files_dir / "val.txt",
        "test": files_dir / "test.txt",
    }

    # Validate everything before copying any images.
    entries_by_split = {}
    seen_sources = {}
    errors = []
    images_root = reg_img_dir.resolve()

    for split_name, split_file in split_files.items():
        entries = read_split_file(split_file)
        entries_by_split[split_name] = []

        for image_name, class_number in entries:
            if class_number not in classes:
                errors.append(
                    f"{split_name}: unknown class {class_number} "
                    f"for {image_name}"
                )
                continue

            source = (reg_img_dir / image_name).resolve()

            # Require the image to be inside reg_img_dir.
            if not source.is_relative_to(images_root):
                errors.append(
                    f"{split_name}: image path is outside reg_img_dir: "
                    f"{image_name}"
                )
                continue

            if not source.is_file():
                errors.append(
                    f"{split_name}: image not found: {source}"
                )
                continue

            if source in seen_sources:
                errors.append(
                    f"{split_name}: {image_name} is listed more than once "
                    f"(already listed in {seen_sources[source]})."
                )
                continue

            seen_sources[source] = split_name

            # Preserve subfolders from the image path to avoid collisions.
            relative_image_path = source.relative_to(images_root)

            destination = (
                output_split_all
                / split_name
                / classes[class_number]
                / relative_image_path
            )

            entries_by_split[split_name].append((source, destination))

    if errors:
        print("\nPlease fix these problems before running again:\n")
        for error in errors:
            print(f"  - {error}")

        raise SystemExit(f"\nFound {len(errors)} problem(s). No files copied.")

    # Copy the images after validation succeeds.
    for split_name, entries in entries_by_split.items():
        for source, destination in entries:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

        print(f"{split_name}: copied {len(entries)} images")


def prepare_broad_insects():
    if not classifer.is_dir():
        raise FileNotFoundError(
            f"Could not find: {classifer.resolve()}"
        )

    gwss_dir = classifer / gwss

    if not gwss_dir.is_dir():
        raise FileNotFoundError(
            f"Could not find GWSS folder: {gwss_dir.resolve()}\n"
            "Check that GWSS_FOLDER_NAME matches your folder name."
        )

    if broad.exists():
        raise FileExistsError(
            f"Output folder already exists: {broad.resolve()}\n"
            "Choose a different output folder or remove the old one."
        )

    count = 0

    for class_dir in sorted(classifer.iterdir()):
        if not class_dir.is_dir() or class_dir.name == gwss:
            continue

        for image_path in class_dir.rglob("*"):
            if (
                image_path.is_file()
                and image_path.suffix.lower() in image_ext
            ):
                # Keep the class and any nested folders to prevent
                # images with the same filename from overwriting each other.
                relative_path = image_path.relative_to(classifer)
                destination = broad / relative_path

                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, destination)
                count += 1

    if count == 0:
        raise ValueError(
            "No regular insect images were found. Check your paths."
        )

    print(f"Copied {count} regular insect training images.")
    print(f"Broad insect folder: {broad.resolve()}")
    print(f"GWSS training folder: {gwss_dir.resolve()}")




def convert_images():
    if not broad.is_dir():
        raise FileNotFoundError(f"Could not find: {broad.resolve()}")

    converted = 0
    skipped = 0
    failed = []

    for image_path in broad.rglob("*"):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in image_ext:
            continue

        try:
            with Image.open(image_path) as image:
                # Leave ordinary RGB images unchanged.
                if image.mode == "RGB" and "transparency" not in image.info:
                    skipped += 1
                    continue

                # Respect image orientation if it is stored in metadata.
                image = ImageOps.exif_transpose(image)

                # Put transparent pixels on a white background.
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                rgb_image = Image.alpha_composite(background, rgba).convert("RGB")

            # Overwrites the image in the copied GAN preparation folder.
            rgb_image.save(image_path)
            converted += 1

        except Exception as error:
            failed.append((image_path, str(error)))

    print(f"Converted to RGB: {converted}")
    print(f"Already RGB: {skipped}")
    print(f"Failed: {len(failed)}")

    for path, error in failed:
        print(f"  {path}: {error}")


    

    

def main():
    split_images()
    organize_dataset()
    prepare_broad_insects()
    convert_images()


if __name__ == "__main__":
    main()


# uv run python stylegan3/dataset_tool.py \
#   --source=data/processed/stylegan/broad_insects \
#   --dest=data/processed/stylegan/broad_insects_256.zip \
#   --resolution=256x256

# uv run python stylegan3/dataset_tool.py \
#   --source=data/processed/split_all/train/gwss \
#   --dest=data/procssed/stylegan/gwss_train_256.zip \
#   --resolution=256x256