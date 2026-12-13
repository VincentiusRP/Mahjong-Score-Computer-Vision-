import 'dart:io';
import 'dart:typed_data';

import 'package:mahjong_scorer/mahjong_scorer.dart';
import 'package:material_ui/material_ui.dart';

import 'fan_examples.dart';
import 'pipeline.dart';
import 'tile_widgets.dart';

/// Satu ubin di tangan yang sedang ditampilkan (hasil scan, bisa dikoreksi pengguna).
class HandTile {
  HandTile(this.code, {this.crop, this.unsure = false});
  String code;
  final Uint8List? crop;
  bool unsure;
}

class ResultScreen extends StatefulWidget {
  const ResultScreen({super.key, required this.pipeline, required this.photoPath});

  final Future<TilePipeline> pipeline;
  final String photoPath;

  @override
  State<ResultScreen> createState() => _ResultScreenState();
}

class _ResultScreenState extends State<ResultScreen> {
  List<HandTile>? _hand;
  PhotoQuality _quality = PhotoQuality.none;
  String? _error;

  @override
  void initState() {
    super.initState();
    _scan();
  }

  Future<void> _scan() async {
    try {
      final p = await widget.pipeline;
      final out = await p.scan(await File(widget.photoPath).readAsBytes());
      if (!mounted) return;
      setState(() {
        _hand = [for (final t in out.tiles) HandTile(t.code, crop: t.crop, unsure: t.unsure)];
        _quality = out.quality;
      });
    } catch (e) {
      if (mounted) setState(() => _error = 'Foto tidak bisa diproses: $e');
    }
  }

  Future<void> _edit(int i) async {
    final t = _hand![i];
    final r = await showTilePicker(context, current: t.code, crop: t.crop, canRemove: true);
    if (r == null) return;
    setState(() {
      switch (r) {
        case ReplaceTile(:final code):
          t
            ..code = code
            ..unsure = false;
        case RemoveTile():
          _hand!.removeAt(i);
      }
    });
  }

  Future<void> _add() async {
    final r = await showTilePicker(context);
    if (r is ReplaceTile) setState(() => _hand!.add(HandTile(r.code)));
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Hasil')),
      body: _error != null
          ? _Message(icon: Icons.error_outline, text: _error!)
          : _hand == null
              ? const _Message(icon: null, text: 'Membaca ubin...')
              : _hand!.isEmpty
                  ? const _Message(
                      icon: Icons.search_off,
                      text: 'Tidak ada ubin yang terbaca. Coba foto lagi dengan cahaya yang cukup, '
                          'semua ubin dalam satu baris.',
                    )
                  : _body(context),
    );
  }

  Widget _body(BuildContext context) {
    final hand = _hand!;
    final result = scoreHand([for (final t in hand) t.code]);
    final unsure = hand.where((t) => t.unsure).length;
    final warnings = _quality.warnings(handComplete: result.isWin);
    final theme = Theme.of(context);

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        for (final w in warnings)
          Card(
            color: const Color(0xFFFFF4CC),
            child: ListTile(leading: const Icon(Icons.photo_camera_outlined), title: Text(w)),
          ),
        if (warnings.isNotEmpty) const SizedBox(height: 8),
        _ScoreHeader(result: result),
        const SizedBox(height: 20),
        Text('Ubin terbaca (${hand.length})', style: theme.textTheme.titleMedium),
        const SizedBox(height: 4),
        Text(
          unsure > 0
              ? '$unsure ubin bertanda kuning mungkin salah baca. Ketuk ubin untuk mengganti.'
              : 'Ketuk ubin kalau ada yang salah baca.',
          style: theme.textTheme.bodyMedium,
        ),
        const SizedBox(height: 8),
        Wrap(
          spacing: 4,
          runSpacing: 6,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            for (var i = 0; i < hand.length; i++) TileFace(hand[i].code, unsure: hand[i].unsure, onTap: () => _edit(i)),
            IconButton.outlined(onPressed: _add, icon: const Icon(Icons.add), tooltip: 'Tambah ubin'),
          ],
        ),
        if (result.flowersIgnored > 0) ...[
          const SizedBox(height: 8),
          Text(
            '${result.flowersIgnored} ubin bunga/musim tidak dihitung di mode pemula.',
            style: theme.textTheme.bodySmall,
          ),
        ],
        const SizedBox(height: 24),
        if (result.errors.isNotEmpty)
          for (final e in result.errors)
            Card(
              color: theme.colorScheme.errorContainer,
              child: ListTile(leading: const Icon(Icons.warning_amber), title: Text(e)),
            )
        else if (result.isWin) ...[
          Text('Susunan tangan', style: theme.textTheme.titleMedium),
          const SizedBox(height: 8),
          for (final g in result.groups) _GroupRow(group: g),
          const SizedBox(height: 16),
          Text('Kenapa ${result.totalFan} fan?', style: theme.textTheme.titleMedium),
          const SizedBox(height: 8),
          for (final f in result.fans) _FanCard(fan: f),
        ] else if (result.notWin != null)
          _NotWinCard(info: result.notWin!),
      ],
    );
  }
}

class _Message extends StatelessWidget {
  const _Message({required this.icon, required this.text});
  final IconData? icon;
  final String text;

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(32),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            icon == null ? const CircularProgressIndicator() : Icon(icon, size: 48),
            const SizedBox(height: 16),
            Text(text, textAlign: TextAlign.center),
          ],
        ),
      ),
    );
  }
}

/// Total fan besar di atas (PRD F11).
class _ScoreHeader extends StatelessWidget {
  const _ScoreHeader({required this.result});
  final ScoreResult result;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final cs = theme.colorScheme;
    final win = result.isWin;
    return Card(
      color: win ? cs.primaryContainer : cs.surfaceContainerHighest,
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 20, horizontal: 16),
        child: Column(
          children: [
            if (win) ...[
              Text('${result.totalFan}', style: theme.textTheme.displayLarge?.copyWith(fontWeight: FontWeight.bold)),
              Text(result.isLimit ? 'fan (tangan batas)' : 'fan', style: theme.textTheme.titleLarge),
            ] else
              Text(
                result.errors.isNotEmpty ? 'Cek ubinnya dulu' : 'Belum menang',
                style: theme.textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.bold),
              ),
          ],
        ),
      ),
    );
  }
}

const _kindLabel = {
  'urutan': 'Urutan',
  'tiga sama': 'Tiga sama',
  'kong': 'Kong',
  'pasangan': 'Pasangan',
};

/// Satu set atau pasangan (PRD F10).
class _GroupRow extends StatelessWidget {
  const _GroupRow({required this.group});
  final TileGroup group;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 8),
      child: Row(
        children: [
          SizedBox(
            width: 92,
            child: Text(_kindLabel[group.kind] ?? group.kind, style: Theme.of(context).textTheme.labelLarge),
          ),
          for (final c in group.tiles) Padding(padding: const EdgeInsets.only(right: 3), child: TileFace(c, height: 44)),
        ],
      ),
    );
  }
}

/// Satu pola: nama, nama Tionghoa, fan, penjelasan singkat (PRD F11, F14).
class _FanCard extends StatelessWidget {
  const _FanCard({required this.fan});
  final FanItem fan;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final example = kFanExamples[fan.id];
    return Card(
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: example == null ? null : () => _showExample(context, example),
        child: Padding(
          padding: const EdgeInsets.all(14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Text.rich(TextSpan(children: [
                      TextSpan(text: fan.name, style: theme.textTheme.titleMedium),
                      TextSpan(
                          text: '  ${fan.nameCn}',
                          style: theme.textTheme.titleMedium?.copyWith(color: theme.hintColor)),
                    ])),
                  ),
                  Text('+${fan.fan} fan',
                      style: theme.textTheme.titleMedium
                          ?.copyWith(color: theme.colorScheme.primary, fontWeight: FontWeight.bold)),
                ],
              ),
              const SizedBox(height: 6),
              Text(fan.explanation, style: theme.textTheme.bodyMedium),
              if (example != null) ...[
                const SizedBox(height: 6),
                Text('Ketuk untuk lihat contoh',
                    style: theme.textTheme.labelMedium?.copyWith(color: theme.colorScheme.primary)),
              ],
            ],
          ),
        ),
      ),
    );
  }

  /// Kartu contoh pola (PRD F13).
  void _showExample(BuildContext context, FanExample example) {
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (context) {
        final theme = Theme.of(context);
        return SafeArea(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(20, 0, 20, 20),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text('${fan.name}  ${fan.nameCn}', style: theme.textTheme.titleLarge),
                const SizedBox(height: 8),
                Text(example.rule, style: theme.textTheme.bodyLarge),
                const SizedBox(height: 16),
                Text('Contoh', style: theme.textTheme.titleSmall),
                const SizedBox(height: 8),
                Wrap(
                  spacing: 3,
                  runSpacing: 6,
                  children: [for (final c in example.tiles) TileFace(c, height: 40)],
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

/// Tangan belum menang: apa yang kurang, dalam satu kalimat (PRD F12).
class _NotWinCard extends StatelessWidget {
  const _NotWinCard({required this.info});
  final NotWinInfo info;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Card(
          child: ListTile(
            leading: const Icon(Icons.lightbulb_outline),
            title: Text(info.headline),
            subtitle: Text(info.hint),
          ),
        ),
        if (info.done.isNotEmpty) ...[
          const SizedBox(height: 12),
          Text('Sudah jadi', style: theme.textTheme.titleMedium),
          const SizedBox(height: 8),
          for (final g in info.done) _GroupRow(group: g),
        ],
        if (info.leftover != null) ...[
          const SizedBox(height: 12),
          Text('Belum masuk set', style: theme.textTheme.titleMedium),
          const SizedBox(height: 8),
          Wrap(spacing: 3, children: [for (final c in info.leftover!.tiles) TileFace(c, height: 44)]),
        ],
      ],
    );
  }
}
