// Widget tests for the Android client (M6) and the UI redesign.
//
// They run without a device: the HTTP layer is replaced by a mock backend
// that answers with the documented payloads from docs/api.md, so the tests
// check the client contract (survey picker, welcome state, structured
// answer, expandable sources, refusals, errors) rather than the network.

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
      'name': 'Consumer Price Index (CPI) - New Series with Base Year 2024',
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
    },
    {
      'survey_id': 'nhis_2026',
      'name': 'National Household Income Survey (NHIS) 2026',
      'round': 'April 2026 - March 2027',
      'pages_total': 208,
      'documents': [
        {
          'document_id': 'instructions_vol1',
          'title': 'Instructions to Field Staff, Vol. I: National Household '
              'Income Survey, 2026',
          'version': 'v1.0',
          'effective_date': '2026-02',
          'pages_indexed': 175,
        },
        {
          'document_id': 'schedules_vol2',
          'title': 'Schedules 0.0 and NHIS2026, Vol. II: National Household '
              'Income Survey, 2026',
          'version': 'v1.0',
          'effective_date': '2026-02',
          'pages_indexed': 33,
        },
      ],
    }
  ]
};

const _healthPayload = {
  'status': 'ok',
  'index_ready': true,
  'index_version': '484629a04d5d',
  'llm': 'qwen2.5:3b',
  'llm_loaded': true,
  'embeddings': 'all-MiniLM-L6-v2',
  'surveys_indexed': ['cpi_2024', 'nhis_2026'],
  'uptime_s': 12.0,
};

Map<String, dynamic> _answeredPayload() => {
      'status': 'answered',
      'answer': {
        'situation': 'The dwelling belongs to a relative.',
        'instruction': 'Such dwellings should not be retained in the sample [1].',
        'application': 'Substitute another suitable dwelling.',
        'source_summary': 'CPI 2024, FAQs > 10, printed p. 71 [1]',
        'limitation': 'Confirm with the survey supervisor before substituting.',
      },
      'citations': [
        {
          'citation_id': 1,
          'document_title': 'Instructions to Field Staff for CPI',
          'document_version': 'v2.0',
          'section': 'Chapter VI > 6.32',
          'page': 71,
          'snippet': 'If the owner takes nominal charges for rent because the tenant is '
              'a relative, such dwellings should not be retained in the sample.',
          'retrieval_score': 0.0155,
          'chunk_id': 'cpi_2024-field_manual-v2.0-c0119',
        }
      ],
      'warnings': <String>[],
      'provenance': {
        'survey_id': 'cpi_2024',
        'index_version': '484629a04d5d',
        'llm': 'qwen2.5:3b',
        'embeddings': 'all-MiniLM-L6-v2',
        'prompt_version': 'v1',
        'latency_ms': {'retrieval': 240, 'generation': 60000},
      },
    };

/// The same answer as the backend returns it for a Hindi question: prose in
/// Hindi, the manual's quotation still in English, and a labelled Hindi
/// rendering of that quotation.
Map<String, dynamic> _hindiPayload() {
  final payload = _answeredPayload();
  final answer = payload['answer'] as Map;
  answer['situation'] = 'मकान किसी रिश्तेदार का है।';
  answer['instruction'] =
      'Such dwellings should not be retained in the sample [1].';
  answer['instruction_hi'] = 'ऐसे आवासों को नमूने में नहीं रखा जाना चाहिए [1]।';
  answer['application'] = 'कोई अन्य उपयुक्त आवास रखें।';
  answer['limitation'] = 'बदलने से पहले पर्यवेक्षक से पुष्टि करें।';
  final provenance = payload['provenance'] as Map;
  provenance['answer_language'] = 'hi';
  provenance['question_language'] = 'hi';
  provenance['translation'] = 'machine';
  return payload;
}

/// Builds a client whose backend answers the three endpoints the app uses.
ApiClient _mockClient({required Map<String, dynamic> askPayload,
    Map<String, dynamic>? surveysPayload,
    List<String>? asked, int? failStatus}) {
  final client = MockClient((http.Request request) async {
    final path = request.url.path;
    if (path == '/health') {
      return http.Response(jsonEncode(_healthPayload), 200);
    }
    if (path == '/api/v1/surveys') {
      return http.Response(
          jsonEncode(surveysPayload ?? _surveysPayload), 200);
    }
    if (path == '/api/v1/ask') {
      asked?.add(request.body);
      if (failStatus != null) {
        return http.Response(
          '{"error":{"code":"internal_error","message":"boom",'
          '"retryable":true}}',
          failStatus,
        );
      }
      return http.Response(jsonEncode(askPayload), 200,
          headers: {'content-type': 'application/json; charset=utf-8'});
    }
    return http.Response('{"error":{"code":"not_found"}}', 404);
  });
  return ApiClient(httpClient: client);
}

Widget _app(ApiClient client) => MoSpiApp(client: client);

void main() {
  // --- header and welcome ---------------------------------------------------

  testWidgets('the header names the product, the organisation and the manual',
      (WidgetTester tester) async {
    await tester.pumpWidget(_app(_mockClient(askPayload: _answeredPayload())));
    await tester.pumpAndSettle();

    expect(find.text('MoSPI Survey Assistant'), findsOneWidget);
    expect(find.text('MoSPI'), findsOneWidget);
    expect(find.text('AI-powered assistance for survey field operations'),
        findsOneWidget);
    // The manual line is the document title from the surveys payload, not a
    // per-survey UI label.
    expect(find.textContaining('Instructions to Field Staff for CPI'),
        findsWidgets);
    expect(find.text('connected'), findsOneWidget);
  });

  testWidgets('the welcome state is survey-neutral and names the manual',
      (WidgetTester tester) async {
    await tester.pumpWidget(_app(_mockClient(askPayload: _answeredPayload())));
    await tester.pumpAndSettle();

    expect(find.text('How can I help with your survey work?'), findsOneWidget);
    expect(
      find.textContaining('field procedures, data collection'),
      findsOneWidget,
    );
    expect(find.text('Selected manual'), findsOneWidget);
    expect(find.text('Instructions to Field Staff for CPI'), findsWidgets);
    expect(find.text('v2.0 · effective 2026-06 · 78 pages'), findsOneWidget);
    expect(
      find.text('Ask a question about the selected survey or manual'),
      findsOneWidget,
    );
    expect(find.text('How frequently are CPI prices collected?'), findsOneWidget);
  });

  testWidgets('a suggested question is submitted through the normal path',
      (WidgetTester tester) async {
    final asked = <String>[];
    await tester.pumpWidget(
        _app(_mockClient(askPayload: _answeredPayload(), asked: asked)));
    await tester.pumpAndSettle();

    await tester.ensureVisible(
        find.text('How frequently are CPI prices collected?'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('How frequently are CPI prices collected?'));
    await tester.pumpAndSettle();

    expect(asked, hasLength(1));
    expect(jsonDecode(asked.single)['question'],
        'How frequently are CPI prices collected?');
    expect(jsonDecode(asked.single)['survey_id'], 'cpi_2024');
  });

  testWidgets('switching survey clears the thread and uses the new manual',
      (WidgetTester tester) async {
    final asked = <String>[];
    await tester.pumpWidget(
        _app(_mockClient(askPayload: _answeredPayload(), asked: asked)));
    await tester.pumpAndSettle();

    // Ask in CPI so there is a thread to clear.
    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();
    expect(find.text('Answer'), findsOneWidget);

    await tester.tap(find.byType(DropdownButton<String>));
    await tester.pumpAndSettle();
    await tester.tap(find
        .text('National Household Income Survey (NHIS) 2026 '
            '(April 2026 - March 2027)')
        .last);
    await tester.pumpAndSettle();

    // The CPI answer is gone; the welcome state now describes the NHIS manual.
    expect(find.text('Answer'), findsNothing);
    expect(find.text('How can I help with your survey work?'), findsOneWidget);
    expect(find.textContaining('Instructions to Field Staff, Vol. I'),
        findsWidgets);
    expect(find.text('What is FSU?'), findsOneWidget);
    expect(find.text('How frequently are CPI prices collected?'), findsNothing);

    await tester.ensureVisible(find.text('What is FSU?'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('What is FSU?'));
    await tester.pumpAndSettle();
    expect(jsonDecode(asked.last)['survey_id'], 'nhis_2026');
  });

  testWidgets('without a configured manual the app says so and offers no '
      'questions', (WidgetTester tester) async {
    await tester.pumpWidget(_app(_mockClient(
        askPayload: _answeredPayload(),
        surveysPayload: {'surveys': <dynamic>[]})));
    await tester.pumpAndSettle();

    expect(find.text('No survey manual is available'), findsOneWidget);
    expect(find.text('No manual available'), findsOneWidget);
    expect(find.text('Try one of these'), findsNothing);
    expect(find.text('Selected manual'), findsNothing);
    expect(find.textContaining('configured on the server'), findsOneWidget);
  });

  // --- structured answer ----------------------------------------------------

  testWidgets('the answer is shown as labelled sections with its sources',
      (WidgetTester tester) async {
    await tester.pumpWidget(_app(_mockClient(askPayload: _answeredPayload())));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(find.text('Answer'), findsOneWidget);
    expect(find.textContaining('The dwelling belongs to a relative.'),
        findsOneWidget);
    expect(find.text('Explanation'), findsOneWidget);
    expect(find.textContaining('Substitute another suitable dwelling'),
        findsOneWidget);
    expect(find.text('Manual instruction'), findsOneWidget);
    expect(find.text('Limitation'), findsOneWidget);
    expect(find.text('Sources & Manual References'), findsOneWidget);
    // The explanation is labelled as the assistant's reading, not the manual.
    expect(find.textContaining('not the manual’s own wording'), findsOneWidget);
  });

  testWidgets('the direct answer is shown before the manual quotation',
      (WidgetTester tester) async {
    await tester.pumpWidget(_app(_mockClient(askPayload: _answeredPayload())));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    final answerY = tester.getTopLeft(find.text('Answer')).dy;
    final explanationY = tester.getTopLeft(find.text('Explanation')).dy;
    final instructionY = tester.getTopLeft(find.text('Manual instruction')).dy;
    expect(answerY, lessThan(explanationY));
    expect(explanationY, lessThan(instructionY));
  });

  testWidgets('a source card is collapsed by default and opens on tap',
      (WidgetTester tester) async {
    await tester.pumpWidget(_app(_mockClient(askPayload: _answeredPayload())));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    // Collapsed: the passage is not on screen yet. "nominal charges" appears
    // only in the retrieved passage, not in the answer text.
    expect(find.text('Supporting passage'), findsNothing);
    expect(find.textContaining('nominal charges'), findsNothing);

    final title = find.text('Instructions to Field Staff for CPI').first;
    await tester.ensureVisible(title);
    await tester.pumpAndSettle();
    await tester.tap(title);
    await tester.pumpAndSettle();

    expect(find.text('Supporting passage'), findsOneWidget);
    expect(find.textContaining('nominal charges'), findsOneWidget);
    // The location and page come from the backend's own metadata.
    expect(find.textContaining('Chapter VI'), findsWidgets);
    expect(find.text('Page 71'), findsOneWidget);
  });

  testWidgets('an empty limitation is never shown as NONE',
      (WidgetTester tester) async {
    final payload = _answeredPayload();
    (payload['answer'] as Map)['limitation'] = 'NONE';
    (payload['answer'] as Map)['situation'] = '';

    await tester.pumpWidget(_app(_mockClient(askPayload: payload)));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(find.text('NONE'), findsNothing);
    expect(find.text('Limitation'), findsNothing);
    expect(find.text('Answer'), findsNothing);
  });

  testWidgets('an answer without sources says so', (WidgetTester tester) async {
    final payload = _answeredPayload();
    payload['citations'] = <dynamic>[];

    await tester.pumpWidget(_app(_mockClient(askPayload: payload)));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(
      find.text('No source references were returned for this answer.'),
      findsOneWidget,
    );
  });

  testWidgets('a partially supported answer keeps the answer primary and puts '
      'the caveat below it', (WidgetTester tester) async {
    final payload = _answeredPayload();
    (payload['answer'] as Map)['limitation'] =
        'Some statements in this answer could not be fully verified against '
        'the cited passages; treat them as provisional and confirm them in '
        'the manual.';
    payload['warnings'] = <String>['claim_partially_supported'];

    await tester.pumpWidget(_app(_mockClient(askPayload: payload)));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    final answerY = tester.getTopLeft(find.text('Answer')).dy;
    final noteY = tester.getTopLeft(find.text('Verification note')).dy;
    expect(answerY, lessThan(noteY));
    expect(find.textContaining('could not be fully verified'), findsOneWidget);
    // The internal code is not repeated as a raw chip.
    expect(find.text('claim_partially_supported'), findsNothing);
  });

  testWidgets('a token-limited answer is flagged explicitly',
      (WidgetTester tester) async {
    final payload = _answeredPayload();
    payload['warnings'] = <String>['answer_truncated'];

    await tester.pumpWidget(_app(_mockClient(askPayload: payload)));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(find.text('Answer may be incomplete'), findsOneWidget);
    expect(find.textContaining('maximum response length'), findsOneWidget);
    final answerY = tester.getTopLeft(find.text('Answer')).dy;
    final noteY = tester.getTopLeft(find.text('Answer may be incomplete')).dy;
    expect(answerY, lessThan(noteY));
    expect(find.text('answer_truncated'), findsNothing);
  });

  testWidgets('a long answer is shown in full, with its formatting',
      (WidgetTester tester) async {
    final payload = _answeredPayload();
    final longBody = [
      'Follow these steps in order:',
      '1. Open the schedule and confirm the household identifier.',
      '2. Record every member before asking about income.',
      '3. Check the total against the control sheet.',
      for (var i = 0; i < 40; i++)
        'Additional guidance line $i explains the same procedure in more detail.',
      'END-OF-LONG-ANSWER',
    ].join('\n');
    (payload['answer'] as Map)['application'] = longBody;

    await tester.pumpWidget(_app(_mockClient(askPayload: payload)));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    // The whole string is in the widget tree: nothing is clipped by maxLines.
    expect(find.textContaining('END-OF-LONG-ANSWER'), findsOneWidget);
    expect(find.textContaining('1. Open the schedule'), findsOneWidget);
    expect(find.textContaining('3. Check the total'), findsOneWidget);
  });

  testWidgets('an abstention keeps its prominent notice and shows no answer',
      (WidgetTester tester) async {
    await tester.pumpWidget(_app(_mockClient(askPayload: {
      'status': 'insufficient_evidence',
      'answer': {
        'situation': '',
        'instruction': '',
        'application': '',
        'source_summary': '',
        'limitation': 'The approved manuals do not contain enough information '
            'to answer this question.',
      },
      'citations': <dynamic>[],
      'warnings': <String>[],
    })));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(find.text('Not enough evidence in the manual'),
        findsOneWidget);
    expect(find.text('Answer'), findsNothing);
    expect(find.textContaining('do not contain enough information'),
        findsOneWidget);
  });

  // --- refusals and errors --------------------------------------------------

  testWidgets('a term from another manual names the manual to switch to',
      (WidgetTester tester) async {
    await tester.pumpWidget(_app(_mockClient(askPayload: {
      'status': 'insufficient_evidence',
      'answer': {
        'situation': '',
        'instruction': '',
        'application': '',
        'source_summary': '',
        'limitation': "'fsu' is not defined in the manual of the selected "
            'survey. It is defined in National Household Income Survey '
            '(NHIS) 2026 - switch the survey in the picker and ask again.',
      },
      'citations': <dynamic>[],
      'warnings': ['term_defined_in_other_survey'],
    })));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'what is fsu');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(find.text('This term is defined in another manual'), findsOneWidget);
    expect(find.textContaining('switch the survey in the picker'), findsOneWidget);
    expect(find.text('Not enough evidence in the manual'), findsNothing);
  });

  testWidgets('a failed request keeps the question and offers a retry',
      (WidgetTester tester) async {
    final asked = <String>[];
    await tester.pumpWidget(
        _app(_mockClient(askPayload: _answeredPayload(), asked: asked,
            failStatus: 500)));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    // The question stays on screen, the failure is stated plainly.
    expect(find.text('What rent do I record?'), findsOneWidget);
    expect(
      find.text("We couldn't retrieve an answer right now. Please try again."),
      findsOneWidget,
    );
    expect(find.text('Try again'), findsOneWidget);

    await tester.tap(find.text('Try again'));
    await tester.pumpAndSettle();
    expect(asked.length, greaterThanOrEqualTo(2));
  });

  testWidgets('Enter sends the question exactly once',
      (WidgetTester tester) async {
    final asked = <String>[];
    await tester.pumpWidget(
        _app(_mockClient(askPayload: _answeredPayload(), asked: asked)));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'What rent do I record?');
    await tester.testTextInput.receiveAction(TextInputAction.send);
    await tester.pumpAndSettle();

    expect(asked, hasLength(1));
    expect(jsonDecode(asked.single)['question'], 'What rent do I record?');
  });

  testWidgets('an empty question is reported instead of being sent',
      (WidgetTester tester) async {
    final asked = <String>[];
    await tester.pumpWidget(
        _app(_mockClient(askPayload: _answeredPayload(), asked: asked)));
    await tester.pumpAndSettle();

    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(asked, isEmpty);
    expect(find.text('Type a question first.'), findsOneWidget);
  });

  // --- Hindi ----------------------------------------------------------------

  testWidgets('the chosen answer language is sent with the question',
      (WidgetTester tester) async {
    final asked = <String>[];
    await tester.pumpWidget(
        _app(_mockClient(askPayload: _answeredPayload(), asked: asked)));
    await tester.pumpAndSettle();

    // Default is Auto: the question's script decides.
    await tester.tap(find.text('Auto'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('हिंदी').last);
    await tester.pumpAndSettle();

    // The welcome state previews the language that will be used.
    expect(find.text('आपके सर्वेक्षण कार्य में मैं कैसे सहायता कर सकता हूँ?'),
        findsOneWidget);

    await tester.enterText(find.byType(TextField), 'किराया कैसे दर्ज करें?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(asked, hasLength(1));
    expect(jsonDecode(asked.single)['language'], 'hi');
    expect(jsonDecode(asked.single)['question'], 'किराया कैसे दर्ज करें?');
  });

  testWidgets('a Hindi answer is labelled in Hindi and keeps the quotation',
      (WidgetTester tester) async {
    await tester.pumpWidget(_app(_mockClient(askPayload: _hindiPayload())));
    await tester.pumpAndSettle();

    await tester.enterText(find.byType(TextField), 'किराया कैसे दर्ज करें?');
    await tester.tap(find.byTooltip('Send question'));
    await tester.pumpAndSettle();

    expect(find.text('उत्तर'), findsOneWidget);
    expect(find.text('सरल व्याख्या'), findsOneWidget);
    expect(find.text('मैनुअल निर्देश'), findsOneWidget);
    expect(find.text('सीमा'), findsOneWidget);
    expect(find.text('स्रोत और मैनुअल संदर्भ'), findsOneWidget);
    expect(find.textContaining('कोई अन्य उपयुक्त आवास'), findsOneWidget);

    // The approved wording is still quoted in English...
    expect(find.textContaining('should not be retained in the sample'),
        findsOneWidget);
    // ...and the Hindi rendering is clearly labelled as machine translation.
    expect(find.text('हिंदी अनुवाद · मशीनी अनुवाद'), findsOneWidget);
    expect(find.textContaining('ऐसे आवासों को'), findsOneWidget);
    // Section labels of the English layout are gone.
    expect(find.text('Answer'), findsNothing);
  });
}
