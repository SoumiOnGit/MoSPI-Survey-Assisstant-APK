// HTTP client for the MoSPI backend (docs/api.md).
// The base URL is injected at build time:
//   flutter build apk --dart-define=API_BASE=https://your-backend.example.com
// The default below is the deployed cloud backend, so a release build never
// falls back to a laptop/emulator address.

import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

import 'models.dart';

/// Lifecycle phases the backend exposes for a queued question.
enum AskPhase { submitted, queued, processing }

/// One progress update for the waiting UI. The request id is safe to show in
/// diagnostics; it never contains the question or the answer.
class AskProgress {
  final AskPhase phase;
  final String requestId;
  final int? queuePosition;

  const AskProgress({
    required this.phase,
    required this.requestId,
    this.queuePosition,
  });
}

typedef AskProgressCallback = void Function(AskProgress progress);

class ApiClient {
  ApiClient({
    http.Client? httpClient,
    String? baseUrl,
  })  : _http = httpClient ?? http.Client(),
        baseUrl = baseUrl ?? defaultBaseUrl;

  final http.Client _http;
  static int _requestCounter = 0;

  static const String defaultBaseUrl = String.fromEnvironment(
    'API_BASE',
    defaultValue: 'https://mospi-survey-assistant.onrender.com',
  );

  String baseUrl;

  

  /// CPU inference on the laptop needs headroom: match the backend client
  /// timeout documented in api.md (120 s) plus network slack. Overridable at
  /// build time for slow machines (--dart-define=API_TIMEOUT_S=300).
  static const int timeoutS = int.fromEnvironment(
    'API_TIMEOUT_S',
    defaultValue: 130,
  );
  static const Duration _timeout = Duration(seconds: timeoutS);

  Future<Map<String, dynamic>> _get(String path) async {
    final http.Response r;
    try {
      r = await _http.get(Uri.parse('$baseUrl$path')).timeout(_timeout);
    } on TimeoutException {
      throw const ApiException(
        statusCode: 0,
        code: 'request_timeout',
        message: 'The request timed out before the assistant replied. '
            'Please try again.',
        retryable: true,
      );
    } on Exception {
      throw const ApiException(
        statusCode: 0,
        code: 'unreachable',
        message: 'Cannot reach the backend. Check that it is running and '
            'that this device is on the same Wi-Fi network.',
        retryable: true,
      );
    }
    return _decode(r);
  }

  Future<Map<String, dynamic>> _post(
    String path,
    Map<String, dynamic> body, {
    Map<String, String>? headers,
  }) async {
    final http.Response r;
    final requestHeaders = <String, String>{
      'Content-Type': 'application/json',
      ...?headers,
    };
    try {
      r = await _http
          .post(
            Uri.parse('$baseUrl$path'),
            headers: requestHeaders,
            body: jsonEncode(body),
          )
          .timeout(_timeout);
    } on TimeoutException {
      // Distinct from "unreachable": the server may still be working, and the
      // investigator needs to know the request itself timed out.
      throw const ApiException(
        statusCode: 0,
        code: 'request_timeout',
        message: 'The request timed out before the assistant replied. '
            'Please try again.',
        retryable: true,
      );
    } on Exception {
      throw const ApiException(
        statusCode: 0,
        code: 'unreachable',
        message: 'Cannot reach the backend. Check that it is running and '
            'that this device is on the same Wi-Fi network.',
        retryable: true,
      );
    }
    return _decode(r);
  }

  Map<String, dynamic> _decode(http.Response r) {
    Map<String, dynamic> envelope;
    try {
      final decoded = jsonDecode(utf8.decode(r.bodyBytes));
      envelope = decoded is Map<String, dynamic> ? decoded : <String, dynamic>{};
    } on FormatException {
      envelope = <String, dynamic>{};
    }
    if (r.statusCode >= 200 && r.statusCode < 300) {
      return envelope;
    }
    final err = envelope['error'] as Map<String, dynamic>? ?? {};
    throw ApiException(
      statusCode: r.statusCode,
      code: err['code'] as String? ?? 'http_${r.statusCode}',
      message: err['message'] as String? ??
          'The backend returned an error (HTTP ${r.statusCode}).',
      retryable: err['retryable'] as bool? ?? r.statusCode >= 500,
    );
  }

  /// GET /health — status "ok" or "degraded".
  Future<Map<String, dynamic>> health() => _get('/health');

  /// GET /api/v1/surveys — survey picker data (FR-10).
  Future<List<SurveyInfo>> surveys() async {
    final body = await _get('/api/v1/surveys');
    final items = body['surveys'] as List? ?? const [];
    return [
      for (final s in items)
        SurveyInfo.fromJson(s as Map<String, dynamic>)
    ];
  }

  /// POST /api/v1/ask — always parses, whatever the status field says
  /// (abstention is HTTP 200, see docs/api.md).
  ///
  /// [language] is "auto" (the question's script decides), "en" or "hi".
  /// [onProgress] receives submitted/queued/processing updates while the
  /// request is in flight. Polling is best-effort: an older backend that does
  /// not implement the status endpoint simply leaves the submitted state.
  Future<AskResponse> ask(
    String question,
    String surveyId, {
    String language = 'auto',
    AskProgressCallback? onProgress,
    String? requestId,
  }) async {
    final rid = requestId ?? _newRequestId();
    onProgress?.call(AskProgress(phase: AskPhase.submitted, requestId: rid));
    Timer? poller;
    if (onProgress != null) {
      poller = Timer.periodic(const Duration(milliseconds: 800), (_) {
        _pollStatus(rid, onProgress);
      });
    }
    try {
      final body = await _post(
        '/api/v1/ask',
        {
          'question': question,
          'survey_id': surveyId,
          'language': language,
        },
        headers: {'X-Request-ID': rid},
      );
      return AskResponse.fromJson(body);
    } finally {
      poller?.cancel();
    }
  }

  Future<void> _pollStatus(
      String requestId, AskProgressCallback onProgress) async {
    try {
      final body = await _get('/api/v1/requests/$requestId');
      final state = body['state'] as String? ?? '';
      final position = body['queue_position'];
      if (state == 'queued') {
        onProgress(AskProgress(
          phase: AskPhase.queued,
          requestId: requestId,
          queuePosition: position is int ? position : null,
        ));
      } else if (state == 'processing') {
        onProgress(AskProgress(
          phase: AskPhase.processing,
          requestId: requestId,
        ));
      }
    } on ApiException {
      // Unknown/evicted request or an older backend: keep the last state.
    }
  }

  static String _newRequestId() {
    final stamp = DateTime.now().microsecondsSinceEpoch.toRadixString(16);
    return 'app-$stamp-${_requestCounter++}';
  }
}
