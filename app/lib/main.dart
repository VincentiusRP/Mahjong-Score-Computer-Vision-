import 'package:material_ui/material_ui.dart';

import 'home_screen.dart';
import 'pipeline.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(MahjongApp(pipeline: TilePipeline.load()));
}

/// Hijau meja mahjong.
const kFelt = Color(0xFF1E6B4E);

class MahjongApp extends StatelessWidget {
  const MahjongApp({super.key, required this.pipeline});

  /// Model dimuat sekali saat aplikasi dibuka.
  final Future<TilePipeline> pipeline;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Skor Mahjong',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: kFelt),
        useMaterial3: true,
      ),
      home: HomeScreen(pipeline: pipeline),
    );
  }
}
