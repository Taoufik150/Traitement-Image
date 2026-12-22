
import hashlib
import shutil
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split

SOURCE = Path(".")
DEST = Path("dataset_clean")

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

# 1. Collecter les images et calculer leurs hash
images = defaultdict(list)

for split in ["Train", "Test"]:
    for cls in CLASSES:
        folder = SOURCE / split / cls

        for path in folder.iterdir():
            if path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                images[digest].append((cls, path))

# 2. Vérifier les conflits de classes
for digest, files in images.items():
    labels = {cls for cls, path in files}

    if len(labels) > 1:
        print("CONFLIT :", [(cls, str(p)) for cls, p in files])
        raise ValueError("Une image identique possède plusieurs labels.")

# 3. Conserver une seule copie par image
unique_images = []

for files in images.values():
    cls, path = sorted(files, key=lambda x: str(x[1]))[0]
    unique_images.append((str(path), cls))

print("Images initiales :", sum(map(len, images.values())))
print("Images uniques :", len(unique_images))
print("Doublons supprimés :", sum(map(len, images.values())) - len(unique_images))

# 4. Séparation Train/Test : 80/20
train_val, test = train_test_split(
    unique_images,
    test_size=0.20,
    random_state=42,
    stratify=[x[1] for x in unique_images]
)

# 5. Séparation Train/Validation : 90/10
train, val = train_test_split(
    train_val,
    test_size=0.10,
    random_state=42,
    stratify=[x[1] for x in train_val]
)

# 6. Copier les images dans les nouveaux dossiers
for split, data in [
    ("train", train),
    ("val", val),
    ("test", test)
]:
    for cls in CLASSES:
        (DEST / split / cls).mkdir(parents=True, exist_ok=True)

    for index, (source, cls) in enumerate(data):
        extension = Path(source).suffix.lower()
        destination = DEST / split / cls / f"{index}_{cls}{extension}"

        shutil.copy2(source, destination)

# 7. Afficher les statistiques
for split in ["train", "val", "test"]:
    print(f"\n{split.upper()}")

    for cls in CLASSES:
        count = len(list((DEST / split / cls).iterdir()))
        print(f"{cls}: {count}")

print("\nDataset propre créé :", DEST)
