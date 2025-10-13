import argparse
import os
import shutil
import nibabel as nib
import glob

try:
    import SimpleITK as sitk
    _HAS_SITK = True
except Exception:
    _HAS_SITK = False


def fix_file(path: str, make_backup: bool = True) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    if make_backup:
        backup_path = path + ".bak"
        if not os.path.exists(backup_path):
            shutil.copy2(path, backup_path)

    img = nib.load(path)

    # 读取并回写 qform / sform（按照你提供的方案）
    qform = img.get_qform()
    if qform is not None:
        img.set_qform(qform)
    sform = img.get_sform()
    if sform is not None:
        img.set_sform(sform)

    nib.save(img, path)
    print(f"Fixed and saved: {path}")


def rewrite_file(path: str, make_backup: bool = True) -> None:
    """Rewrite a NIfTI using SimpleITK to normalize header (fallback)."""
    if not _HAS_SITK:
        raise RuntimeError("SimpleITK not available. Install with: pip install SimpleITK")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    if make_backup:
        backup_path = path + ".bak2"
        if not os.path.exists(backup_path):
            shutil.copy2(path, backup_path)

    img = sitk.ReadImage(path)
    sitk.WriteImage(img, path)
    print(f"Rewrote (SITK): {path}")


def main():
    parser = argparse.ArgumentParser(description="Batch-fix NIfTI qform/sform; optional SITK rewrite.")
    parser.add_argument(
        "--paths",
        nargs="*",
        default=None,
        help="Explicit NIfTI file paths to fix (overrides --roots).",
    )
    parser.add_argument(
        "--roots",
        nargs="*",
        default=[
            r"E:\\ProstateCancer\\dataset\\TRUS-MRI\\train\\us_images",
            r"E:\\ProstateCancer\\dataset\\TRUS-MRI\\train\\us_labels",
            r"E:\\ProstateCancer\\dataset\\TRUS-MRI\\val\\us_images",
            r"E:\\ProstateCancer\\dataset\\TRUS-MRI\\val\\us_labels",
        ],
        help="Directories to scan for *.nii.gz when --paths not provided.",
    )
    parser.add_argument("--no-backup", action="store_true", help="Do not create .bak backups for qform/sform fix")
    parser.add_argument(
        "--rewrite",
        action="store_true",
        help="Additionally rewrite files via SimpleITK (creates .bak2 backups).",
    )
    args = parser.parse_args()

    target_files = []
    if args.paths:
        target_files = list(args.paths)
    else:
        for root in args.roots:
            target_files.extend(glob.glob(os.path.join(root, "*.nii.gz")))

    print(f"Total NIfTI files found: {len(target_files)}")
    for p in target_files:
        try:
            fix_file(p, make_backup=not args.no_backup)
        except Exception as e:
            print(f"[fix] Failed: {p} -> {e}")
        if args.rewrite:
            try:
                rewrite_file(p, make_backup=True)
            except Exception as e:
                print(f"[rewrite] Failed: {p} -> {e}")


if __name__ == "__main__":
    main()


