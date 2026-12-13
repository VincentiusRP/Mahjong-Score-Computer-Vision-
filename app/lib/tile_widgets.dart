import 'dart:typed_data';

import 'package:mahjong_scorer/mahjong_scorer.dart';
import 'package:material_ui/material_ui.dart';

/// Semua pilihan ubin untuk koreksi (PRD F7): 34 ubin + bunga/musim.
const List<String> kPickable = kModelClasses;

/// Nama ubin untuk pengguna, mis. "3 karakter", "naga merah", "bunga/musim".
String tileDisplayName(String code) => code == kFlowerCode ? 'bunga/musim' : tileName(parseTile(code));

/// Gambar ubin dari set milik pengguna (`assets/tiles/<kode>.png`).
class TileFace extends StatelessWidget {
  const TileFace(this.code, {super.key, this.height = 52, this.unsure = false, this.onTap});

  final String code;
  final double height;

  /// Tanda kuning: ubin perlu dicek (PRD F6).
  final bool unsure;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    final face = Container(
      height: height,
      width: height * 0.75,
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(height * 0.1),
        border: Border.all(
          color: unsure ? const Color(0xFFF2B705) : Colors.black26,
          width: unsure ? 3 : 1,
        ),
        boxShadow: const [BoxShadow(color: Colors.black26, blurRadius: 2, offset: Offset(0, 1))],
      ),
      clipBehavior: Clip.antiAlias,
      child: Image.asset('assets/tiles/$code.png', fit: BoxFit.contain),
    );
    return Semantics(
      label: tileDisplayName(code) + (unsure ? ', perlu dicek' : ''),
      button: onTap != null,
      child: onTap == null ? face : InkWell(onTap: onTap, child: face),
    );
  }
}

/// Hasil lembar koreksi: kode pengganti, atau hapus.
sealed class TileEdit {}

class ReplaceTile extends TileEdit {
  ReplaceTile(this.code);
  final String code;
}

class RemoveTile extends TileEdit {}

/// Lembar bawah: crop dari foto (kalau ada) + grid untuk memilih ubin pengganti.
Future<TileEdit?> showTilePicker(
  BuildContext context, {
  String? current,
  Uint8List? crop,
  bool canRemove = false,
}) {
  return showModalBottomSheet<TileEdit>(
    context: context,
    isScrollControlled: true,
    showDragHandle: true,
    builder: (context) {
      final theme = Theme.of(context);
      return SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (current != null)
                Row(
                  children: [
                    if (crop != null) ...[
                      ClipRRect(
                        borderRadius: BorderRadius.circular(6),
                        child: Image.memory(crop, width: 64, height: 64, fit: BoxFit.cover),
                      ),
                      const SizedBox(width: 12),
                    ],
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text('Terbaca: ${tileDisplayName(current)}', style: theme.textTheme.titleMedium),
                          Text('Salah? Pilih ubin yang benar.', style: theme.textTheme.bodyMedium),
                        ],
                      ),
                    ),
                    if (canRemove)
                      TextButton.icon(
                        onPressed: () => Navigator.pop(context, RemoveTile()),
                        icon: const Icon(Icons.delete_outline),
                        label: const Text('Hapus'),
                      ),
                  ],
                )
              else
                Text('Tambah ubin', style: theme.textTheme.titleMedium),
              const SizedBox(height: 12),
              Wrap(
                spacing: 6,
                runSpacing: 6,
                alignment: WrapAlignment.center,
                children: [
                  for (final c in kPickable)
                    TileFace(c, height: 48, onTap: () => Navigator.pop(context, ReplaceTile(c))),
                ],
              ),
            ],
          ),
        ),
      );
    },
  );
}
