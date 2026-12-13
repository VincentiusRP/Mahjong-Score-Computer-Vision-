import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import 'camera_screen.dart';
import 'pipeline.dart';
import 'result_screen.dart';

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key, required this.pipeline});

  final Future<TilePipeline> pipeline;

  void _open(BuildContext context, String path) {
    Navigator.of(context).push(MaterialPageRoute<void>(
      builder: (_) => ResultScreen(pipeline: pipeline, photoPath: path),
    ));
  }

  Future<void> _camera(BuildContext context) async {
    final path = await Navigator.of(context).push<String>(
      MaterialPageRoute(builder: (_) => const CameraScreen()),
    );
    if (path != null && context.mounted) _open(context, path);
  }

  Future<void> _gallery(BuildContext context) async {
    final file = await ImagePicker().pickImage(source: ImageSource.gallery);
    if (file != null && context.mounted) _open(context, file.path);
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              const Spacer(),
              Text('Skor Mahjong', style: theme.textTheme.headlineLarge?.copyWith(fontWeight: FontWeight.bold)),
              const SizedBox(height: 4),
              Text('Mahjong Hong Kong untuk pemula', style: theme.textTheme.titleMedium),
              const SizedBox(height: 32),
              const _Step(n: 1, text: 'Jajarkan 14 ubin tangan menangmu dalam satu baris, gambar menghadap ke atas.'),
              const _Step(n: 2, text: 'Foto dari atas, semua ubin masuk ke dalam kotak panduan.'),
              const _Step(n: 3, text: 'Lihat berapa fan tanganmu, dan kenapa.'),
              const Spacer(),
              FilledButton.icon(
                onPressed: () => _camera(context),
                icon: const Icon(Icons.photo_camera),
                label: const Text('Foto tangan'),
                style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(56)),
              ),
              const SizedBox(height: 12),
              OutlinedButton.icon(
                onPressed: () => _gallery(context),
                icon: const Icon(Icons.photo_library_outlined),
                label: const Text('Pilih dari galeri'),
                style: OutlinedButton.styleFrom(minimumSize: const Size.fromHeight(56)),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _Step extends StatelessWidget {
  const _Step({required this.n, required this.text});
  final int n;
  final String text;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 16),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          CircleAvatar(radius: 14, child: Text('$n')),
          const SizedBox(width: 12),
          Expanded(child: Text(text, style: Theme.of(context).textTheme.bodyLarge)),
        ],
      ),
    );
  }
}
