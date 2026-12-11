// Widget tests for the queued-request lifecycle added in Phase 4.
//
// The mock backend keeps /api/v1/ask open and serves the status endpoint, so
// the tests can assert that the investigator sees submitted, waiting in queue,
// processing, queue-full and timeout states — without a live backend.

import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:field_assistant/api_client.dart';
import 'package:field_assistant/main.dart';

const _surveysPayload = {
  'surveys': [
    {
      'survey_id': 'cpi_2024',
      'name': 'Consumer Price Index (CPI)',
      'round': '2024 series',
      'pages_total': 78,
      'documents': [
        {
          'document_id': 'field_manual',
          'title': 'Instructions to Field Staff for CPI',
          'version': 'v2.0',
          'effective_date': '2026-06',
          'pages_indexed': 78,
        }
      ],
    }
  ]
};

const _healthPayload = {
  'status': 'ok',
  'index_ready': true,
  'index_version': '484629a04d5d',
  'llm': 'fake',
  'llm_loaded': true,
  'embeddings': 'all-MiniLM-L6-v2',
  'surveys_indexed': ['cpi_2024'],
  'uptime_s': 1.0,
};

Map<String, dynamic> _answeredPayload() => {
      'status': 'answered',
      'answer': {
        'situation': 'The dwelling belongs to a relative.',
        'instruction': 'Such dwellings should not be retained [1].',
        'application': 'Substitute another suitable dwelling.',
        'source_summary': 'Field Manual, p. 71 [1]',
        'limitation': '',
      },
      'citations': [
        {
          'citation_id': 1,
          'document_title': 'Instructions to Field Staff for CPI',
          'document_version': 'v2.0',
          'section': 'Chapter VI > 6.32',
          'page': 71,
          'snippet': 'Such dwellings should not be retained in the sample.',
          'retrieval_score': 0.0155,
          'chunk_id': 'cpi_2024-field_manual-v2.0-c0119',
        }
      ],
      'warnings': <String>[],
      'provenance': {
        'survey_id': 'cpi_2024',
        'index_version': '484629a04d5d',
        'llm': 'fake',
        'embeddings': 'all-MiniLM-L6-v2',
        'prompt_version': 'v5',
      },
    };

http.Response _error(int status, String code, String message) =>
    http.Response(
      jsonEncode({
        'error': {'code': code, 'message': message, 'retryable': true}
      }),
      status,
      headers: {'content-type': 'application/json; charset=utf-8'},
    );

ApiClient _client({
  required Future<http.Response> Function() ask,
  Map<String, dynamic>? statusPayload,
  List<String>? asked,
}) {
  final mock = MockClient((http.Request request) async {
    final path = request.url.path;
    if (path == '/health') {
      return http.Response(jsonEncode(_healthPayload), 200);
    }
    if (path == '/api/v1/surveys') {
      return http.Response(jsonEncode(_surveysPayload), 200);
    }
    if (path == '/api/v1/ask') {
      asked?.add(request.body);
      return ask();
    }
    if (path.startsWith('/api/v1/requests/')) {
      return http.Response(
          jsonEncode(statusPayload ?? {'state': 'processing'}), 200);
    }
    return http.Response('{"error":{"code":"not_found"}}', 404);
  });
  return ApiClient(httpClient: mock);
}

Widget _app(ApiClient client) => MoSpiApp(client: client);

void main() {
  testWidgets('shows submitted, then processing, then the answer',
      (WidgetTester tester) async {
    final completer = Completer<http.Response>();
    final client = _client(
      ask: () => completer.future,
      statusPayload: {'state': 'processing'},
    );

    await tester.pumpWidget(_app(client));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), 'What rent?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pump();

    expect(find.text('Request submitted…'), findsOneWidget);

    await tester.pump(const Duration(milliseconds: 900));
    await tester.pump();
    expect(find.text('Processing your question…'), findsOneWidget);

    completer.complete(http.Response(jsonEncode(_answeredPayload()), 200));
    await tester.pumpAndSettle();
    expect(find.text('Processing your question…'), findsNothing);
    expect(find.textContaining('Substitute another suitable dwelling'),
        findsOneWidget);
  });

  testWidgets('shows the queue position while waiting',
      (WidgetTester tester) async {
    final completer = Completer<http.Response>();
    final client = _client(
      ask: () => completer.future,
      statusPayload: {'state': 'queued', 'queue_position': 3},
    );

    await tester.pumpWidget(_app(client));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), 'What rent?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pump(const Duration(milliseconds: 900));
    await tester.pump();

    expect(find.text('Waiting in queue… position 3'), findsOneWidget);

    completer.complete(http.Response(jsonEncode(_answeredPayload()), 200));
    await tester.pumpAndSettle();
  });

  testWidgets('queue full is stated plainly with a retry',
      (WidgetTester tester) async {
    final client = _client(
      ask: () async => _error(429, 'queue_full',
          'The assistant is handling the maximum number of questions.'),
    );

    await tester.pumpWidget(_app(client));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), 'What rent?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(find.text('The assistant is busy right now.'), findsOneWidget);
    expect(find.text('Try again'), findsOneWidget);
  });

  testWidgets('a queue timeout is shown as a timeout, not an outage',
      (WidgetTester tester) async {
    final client = _client(
      ask: () async => _error(
          504, 'queue_timeout', 'no generation slot became free within 30 s'),
    );

    await tester.pumpWidget(_app(client));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), 'What rent?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(find.text('The request timed out.'), findsOneWidget);
    expect(find.text('Try again'), findsOneWidget);
  });

  testWidgets('repeated taps submit exactly one request',
      (WidgetTester tester) async {
    final asked = <String>[];
    final client = _client(
      ask: () async =>
          http.Response(jsonEncode(_answeredPayload()), 200),
      asked: asked,
    );

    await tester.pumpWidget(_app(client));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), 'What rent?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(asked.length, 1);
  });
}
