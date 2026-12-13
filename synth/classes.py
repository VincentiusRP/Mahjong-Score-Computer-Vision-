"""Daftar kelas tile dan pemetaan foto referensi -> kelas.

Notasi kelas:
  1m-9m = Karakter (萬), 1s-9s = Bambu (索), 1p-9p = Bulatan (筒)
  east/south/west/north = Angin, white/green/red = Naga
  bunga = semua bunga & musim digabung jadi 1 kelas (dideteksi lalu diabaikan)
"""

# 35 kelas untuk model deteksi (urutan = id kelas YOLO)
CLASSES = (
    [f"{n}m" for n in range(1, 10)]
    + [f"{n}s" for n in range(1, 10)]
    + [f"{n}p" for n in range(1, 10)]
    + ["east", "south", "west", "north", "white", "green", "red", "bunga"]
)
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}

# Nama tiap foto referensi, sesuai urutan nama file di folder "Dataset mahjong"
# (diurutkan berdasarkan nama file = urutan waktu foto diambil).
PHOTO_NAMES = (
    [f"{n}m" for n in range(1, 10)]          # 0-8   一萬 .. 九萬
    + [f"{n}s" for n in range(1, 10)]        # 9-17  1 Bambu (burung) .. 9 Bambu
    + [f"{n}p" for n in range(1, 10)]        # 18-26 1 Bulatan .. 9 Bulatan
    + ["white", "green", "red"]              # 27-29 Naga Putih, Hijau (發), Merah (中)
    + ["west", "south", "east", "north"]     # 30-33 西 南 東 北
    + ["season1", "season2", "season3", "season4"]  # 34-37 春 夏 秋 冬
    + ["flower1", "flower2", "flower3", "flower4"]  # 38-41 梅 蘭 菊 竹
)


def class_of(tile_name: str) -> str:
    """Nama tile (mis. 'flower2') -> nama kelas model (mis. 'bunga')."""
    if tile_name.startswith(("flower", "season")):
        return "bunga"
    return tile_name
