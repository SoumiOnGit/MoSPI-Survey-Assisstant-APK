
import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';


import 'api_client.dart';
import 'branding.dart';
import 'chat_page.dart';
import 'theme.dart';

/// True for loopback / RFC1918 / link-local hosts, which can only be reached
/// on the same LAN or the phone itself.
bool _looksPrivateOrLocal(String url) {
  final uri = Uri.tryParse(url);
  if (uri == null) return true;
  final host = uri.host.toLowerCase();
  if (host.isEmpty) return true;
  if (host == 'localhost') return true;
  final parts = host.split('.').map(int.tryParse).toList();
  if (parts.length == 4 && !parts.contains(null)) {
    final a = parts[0]!;
    final b = parts[1]!;
    if (a == 10 || a == 127) return true;
    if (a == 192 && b == 168) return true;
    if (a == 172 && b >= 16 && b <= 31) return true;
    if (a == 169 && b == 254) return true;
  }
  return false;
}

/// Whether a URL saved by the gear should survive this build.
///
/// A cloud build (public HTTPS default) ignores a stale LAN/loopback or plain
/// HTTP value, so installing over the old APK cannot silently keep the
/// laptop's address. Local development builds keep the saved value, and the
/// gear can still point at any public HTTPS backend.
bool _keepSavedUrl(String saved, String compiledDefault) {
  if (!compiledDefault.startsWith('https://')) return true;
  if (!saved.startsWith('https://')) return false;
  return !_looksPrivateOrLocal(saved);
}

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  final prefs = await SharedPreferences.getInstance();
  final savedUrl = prefs.getString('backend_base_url');
  final keepSaved = savedUrl != null &&
      savedUrl.trim().isNotEmpty &&
      _keepSavedUrl(savedUrl, ApiClient.defaultBaseUrl);
  if (!keepSaved && savedUrl != null) {
    // Drop a stale LAN/localhost value so it cannot override the cloud URL.
    await prefs.remove('backend_base_url');
  }

  final client = ApiClient(
    baseUrl: keepSaved ? savedUrl : ApiClient.defaultBaseUrl,
  );

  runApp(MoSpiApp(client: client));
}

class MoSpiApp extends StatelessWidget {
  const MoSpiApp({super.key, this.client});

  final ApiClient? client;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: kAppName,
      debugShowCheckedModeBanner: false,
      theme: buildAppTheme(),
      home: ChatPage(client: client),
    );
  }
}
