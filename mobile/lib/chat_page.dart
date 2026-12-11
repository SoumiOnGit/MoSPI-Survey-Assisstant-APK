// Chat screen: header, welcome state, question thread and the structured
// answer view (docs/api.md §2, UI redesign PRD §4-§5).
//
// The screen is presentation only. It sends the same request, parses the
// same response and never adds information the backend did not supply; the
// mapping from response to view data lives in presentation.dart.

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'api_client.dart';
import 'branding.dart';
import 'models.dart';
import 'presentation.dart';
import 'theme.dart';

/// One row in the thread: what the user asked, what came back (answer,
/// abstention, conflict) or a transport/server failure.
class _Message {
  final String question;
  final AskResponse? response;
  final ApiException? error;

  const _Message.user(this.question)
      : response = null,
        error = null;

  const _Message.assistant(this.response)
      : question = '',
        error = null;

  const _Message.failed(this.error)
      : question = '',
        response = null;

  bool get isUser => question.isNotEmpty;
}

/// Questions offered on the welcome screen. They are ordinary questions for
/// the selected manual - they are sent through the same submission path as
/// a typed question (PRD FR-02).
const Map<String, List<String>> _suggestedQuestions = {
  'cpi_2024': [
    'How frequently are CPI prices collected?',
    'What is the importance of price data collection?',
    'Which instructions apply during price collection?',
    'How is rent recorded for an owner-occupied house?',
  ],
  'nhis_2026': [
    'What is FSU?',
    'How is the survey period divided into sub-rounds?',
    'How is imputed consumption from home grown stock recorded?',
    'What should I record if the dwelling belongs to a relative?',
  ],
};

// Hindi suggestions are shown only when the officer picks हिंदी, so the
// welcome screen previews the language they are about to use. One romanised
// question is included on purpose: it is the hardest input to get right.
const Map<String, List<String>> _suggestedQuestionsHindi = {
  'cpi_2024': [
    'सीपीआई में कीमतें कितनी बार एकत्र की जाती हैं?',
    'मकान मालिक के रहने वाले मकान का किराया कैसे दर्ज करें?',
    'कीमत संग्रह के समय कौन-से निर्देश लागू होते हैं?',
    'kiraya kaise darj karein?',
  ],
  'nhis_2026': [
    'FSU क्या है?',
    'सर्वेक्षण अवधि को उप-चक्रों में कैसे बाँटा जाता है?',
    'घर में उगाए गए अनाज की गणना कैसे दर्ज करें?',
    'अगर मकान किसी रिश्तेदार का है तो क्या दर्ज करें?',
  ],
};

/// Suggestions are curated per survey (they cannot be derived from the
/// manifest). A survey without curated questions shows none: falling back to
/// another survey's questions would put CPI wording in front of an NHIS user.
List<String> _suggestionsFor(String? surveyId, String language) {
  if (surveyId == null) return const [];
  final source =
      language == 'hi' ? _suggestedQuestionsHindi : _suggestedQuestions;
  return source[surveyId] ?? const [];
}

class ChatPage extends StatefulWidget {
  /// [client] is injectable so the widget tests can exercise the UI without
  /// a live backend.
  const ChatPage({super.key, this.client});

  final ApiClient? client;

  @override
  State<ChatPage> createState() => _ChatPageState();
}

class _ChatPageState extends State<ChatPage> {
  /// Injected in tests, default client in the app.
  late final ApiClient _client = widget.client ?? ApiClient();
  final TextEditingController _input = TextEditingController();
  final ScrollController _scroll = ScrollController();

  List<SurveyInfo> _surveys = const [];
  String? _surveyId;
  String? _connectionProblem;
  /// "auto" | "en" | "hi" — sent with every question.
  String _language = 'auto';
  final List<_Message> _messages = [];
  bool _sending = false;
  bool _loadingSurveys = true;
  String? _inputHint;
  /// Lifecycle of the in-flight request: submitted, queued or processing.
  AskPhase? _phase;
  int? _queuePosition;

  @override
  void initState() {
    super.initState();
    _bootstrap();
  }

  @override
  void dispose() {
    _input.dispose();
    _scroll.dispose();
    super.dispose();
  }

  Future<void> _bootstrap() async {
    // Health first so connection failures surface immediately.
    try {
      final health = await _client.health();
      final degraded = health['status'] != 'ok';
      setState(() => _connectionProblem = degraded
          ? 'The assistant is running but not ready (index or model '
              'unavailable). Check the laptop.'
          : null);
    } on ApiException catch (e) {
      setState(() => _connectionProblem = e.message);
    } catch (_) {
      setState(() => _connectionProblem =
          'Cannot reach the assistant server. Check that it is running, '
          'then retry.');
    }
    try {
      final surveys = await _client.surveys();
      setState(() {
        _surveys = surveys;
        _surveyId = surveys.isNotEmpty ? surveys.first.surveyId : null;
        _loadingSurveys = false;
      });
    } on ApiException catch (e) {
      setState(() {
        _connectionProblem = e.message;
        _loadingSurveys = false;
      });
    } catch (_) {
      setState(() {
        _connectionProblem =
            'Cannot reach the assistant server. Check that it is running, '
            'then retry.';
        _loadingSurveys = false;
      });
    }
  }

  /// Submit what is in the input. An empty question is reported, not sent
  /// (PRD FR-03).

  Future<void> _showBackendSettings() async {
    final controller = TextEditingController(text: _client.baseUrl);

    final newUrl = await showDialog<String>(
      context: context,
      builder: (dialogContext) => AlertDialog(
        title: const Text('Backend connection'),
        content: TextField(
          controller: controller,
          keyboardType: TextInputType.url,
          decoration: const InputDecoration(
            labelText: 'Backend URL',
            hintText: 'https://mospi-survey-assistant.onrender.com',
            helperText: 'Cloud backend URL (HTTPS).',
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(dialogContext),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () {
              final value = controller.text.trim().replaceAll(
                    RegExp(r'/+$'),
                    '',
                  );
              final uri = Uri.tryParse(value);

              if (uri == null ||
                  !uri.hasAuthority ||
                  uri.host.isEmpty ||
                  !['http', 'https'].contains(uri.scheme) ||
                  uri.path.isNotEmpty ||
                  uri.hasQuery ||
                  uri.hasFragment) {
                ScaffoldMessenger.of(dialogContext).showSnackBar(
                  const SnackBar(
                    content: Text(
                      'Enter a valid URL, e.g. https://mospi-survey-assistant.onrender.com',
                    ),
                  ),
                );
                return;
              }

              Navigator.pop(dialogContext, value);
            },
            child: const Text('Save and connect'),
          ),
        ],
      ),
    );

    controller.dispose();

    if (newUrl == null || !mounted) return;

    final prefs = await SharedPreferences.getInstance();
    await prefs.setString('backend_base_url', newUrl);

    _client.baseUrl = newUrl;

    setState(() {
      _connectionProblem = 'Connecting...';
      _loadingSurveys = true;
      _surveys = const [];
      _surveyId = null;
      _messages.clear();
    });

    await _bootstrap();
  }

  void _submit() {
    if (_sending) return;
    if (_input.text.trim().isEmpty) {
      setState(() => _inputHint = 'Type a question first.');
      return;
    }
    setState(() => _inputHint = null);
    _send();
  }

  Future<void> _send([String? retryQuestion]) async {
    final question = retryQuestion ?? _input.text.trim();
    if (question.isEmpty || _sending || _surveyId == null) return;
    if (retryQuestion == null) {
      _input.clear();
      setState(() => _messages.add(_Message.user(question)));
    } else {
      // Retry: drop the failed row, keep the original question bubble.
      setState(() => _messages.removeWhere((m) => m.error != null));
    }
    setState(() {
      _sending = true;
      _phase = AskPhase.submitted;
      _queuePosition = null;
    });
    _follow();
    try {
      final response = await _client.ask(
        question,
        _surveyId!,
        language: _language,
        onProgress: (progress) {
          if (!mounted) return;
          setState(() {
            _phase = progress.phase;
            _queuePosition = progress.queuePosition;
          });
          _follow();
        },
      );
      setState(() => _messages.add(_Message.assistant(response)));
    } on ApiException catch (e) {
      setState(() => _messages.add(_Message.failed(e)));
    } finally {
      if (mounted) {
        setState(() {
          _sending = false;
          _phase = null;
          _queuePosition = null;
        });
        _follow();
      }
    }
  }

  void _follow() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!_scroll.hasClients) return;
      final target = _scroll.position.maxScrollExtent + 120;
      if (MediaQuery.maybeOf(context)?.disableAnimations ?? false) {
        _scroll.jumpTo(target.clamp(0, _scroll.position.maxScrollExtent));
      } else {
        _scroll.animateTo(
          target.clamp(0, _scroll.position.maxScrollExtent),
          duration: const Duration(milliseconds: 250),
          curve: Curves.easeOut,
        );
      }
    });
  }

  void _retryLast() {
    String? q;
    for (final m in _messages) {
      if (m.isUser) q = m.question;
    }
    if (q != null) _send(q);
  }

  SurveyInfo? get _selectedSurvey {
    for (final s in _surveys) {
      if (s.surveyId == _surveyId) return s;
    }
    return null;
  }

  // ------------------------------------------------------------------ build

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: AppColors.pageBackground,
      body: SafeArea(
        bottom: false,
        child: Column(
          children: [
            _AppHeader(
              manualContext: _manualSummary(),
              status: _connectionChip(),
              picker: _loadingSurveys ? null : _surveyPicker(),
              language: _languagePicker(),
              onSettings: _showBackendSettings,
            ),
            if (_connectionProblem != null)
              _ConnectionBanner(
                message: _connectionProblem!,
                onRetry: _bootstrap,
              ),
            Expanded(child: _conversation()),
            if (_sending)
              _ThinkingRow(phase: _phase, queuePosition: _queuePosition),
            _composer(),
          ],
        ),
      ),
    );
  }

  /// The document(s) the selected survey is answered from, as shown in the
  /// header. Titles, versions and dates come from GET /api/v1/surveys — this
  /// deliberately has no per-survey constants, so a newly indexed manual is
  /// displayed correctly without a frontend change.
  String? _manualSummary() {
    final survey = _selectedSurvey;
    if (survey == null || survey.documents.isEmpty) return null;
    final doc = survey.documents.first;
    final parts = <String>[doc.title];
    if (doc.version.isNotEmpty) parts.add(doc.version);
    if (doc.effectiveDate.isNotEmpty) {
      parts.add('effective ${doc.effectiveDate}');
    }
    if (survey.documents.length > 1) {
      parts.add('+${survey.documents.length - 1} more');
    }
    return parts.join(' · ');
  }

  /// Switch manual context. The thread is cleared on purpose: the previous
  /// answers and citations belong to the previous manual, and leaving them on
  /// screen would silently mix two surveys.
  void _selectSurvey(String? surveyId) {
    if (surveyId == null || surveyId == _surveyId) return;
    setState(() {
      _surveyId = surveyId;
      _messages.clear();
      _input.clear();
      _inputHint = null;
    });
    if (_scroll.hasClients) _scroll.jumpTo(0);
  }

  // ---------------------------------------------------------------- chrome

  /// Language choice: "Auto" follows the script of what the officer types.
  /// Choosing हिंदी makes the assistant answer in Hindi even for an English
  /// question, which is what a demonstration to a Hindi-speaking officer needs.
  Widget _languagePicker() {
    return _LanguageMenu(
      value: _language,
      enabled: !_sending,
      onChanged: (v) => setState(() => _language = v),
    );
  }

  Widget _connectionChip() {
    if (_connectionProblem != null) {
      return const _StatusChip(
        icon: Icons.cloud_off_outlined,
        color: AppColors.danger,
        label: 'offline',
      );
    }
    return const _StatusChip(
      icon: Icons.cloud_done_outlined,
      color: AppColors.success,
      label: 'connected',
    );
  }

  /// The manual picker. The header shows which manual is active; this is how
  /// it is changed (the survey list comes from the backend).
  Widget? _surveyPicker() {
    if (_surveys.isEmpty) return null;
    return DropdownButtonHideUnderline(
      child: DropdownButton<String>(
        isExpanded: true,
        value: _surveyId,
        borderRadius: BorderRadius.circular(Radii.card),
        icon: const Icon(Icons.expand_more_rounded, size: 20),
        style: Theme.of(context).textTheme.bodyMedium?.copyWith(
              color: AppColors.textPrimary,
              fontWeight: FontWeight.w600,
            ),
        items: [
          for (final s in _surveys)
            DropdownMenuItem(value: s.surveyId, child: Text(s.label)),
        ],
        onChanged: _sending ? null : _selectSurvey,
      ),
    );
  }

  // ------------------------------------------------------------ conversation

  Widget _conversation() {
    if (_messages.isEmpty && !_sending) {
      return _WelcomeState(
        survey: _selectedSurvey,
        loading: _loadingSurveys,
        error: _surveys.isEmpty ? _connectionProblem : null,
        questions: _suggestionsFor(_surveyId, _language),
        hindi: _language == 'hi',
        onPick: (q) {
          _input.text = q;
          _submit();
        },
      );
    }
    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: Layout.maxConversationWidth),
        child: ListView.builder(
          controller: _scroll,
          padding: const EdgeInsets.fromLTRB(Layout.pagePadding, Gap.lg,
              Layout.pagePadding, Gap.xl),
          itemCount: _messages.length,
          itemBuilder: (context, i) => _row(_messages[i]),
        ),
      ),
    );
  }

  Widget _row(_Message m) {
    if (m.isUser) return _UserQuestion(question: m.question);
    if (m.error != null) {
      return _ErrorCard(
        message: m.error!.message,
        code: m.error!.code,
        retryable: m.error!.retryable,
        onRetry: _retryLast,
      );
    }
    return _AnswerCard(response: m.response!);
  }

  // ------------------------------------------------------------------ input

  /// Composer hint. The wording is survey-neutral; the selected manual is
  /// named in the header, not spelled out here.
  String get _composerHint {
    final hi = _language == 'hi';
    if (_surveyId != null) {
      return hi
          ? 'चयनित सर्वेक्षण या मैनुअल के बारे में प्रश्न पूछें'
          : 'Ask a question about the selected survey or manual';
    }
    if (_loadingSurveys) {
      return hi ? 'सर्वेक्षण मैनुअल लोड हो रहे हैं…' : 'Loading survey manuals…';
    }
    if (_surveys.isEmpty && _connectionProblem != null) {
      return hi ? 'सहायक सर्वर की प्रतीक्षा में' : 'Waiting for the assistant server';
    }
    return hi ? 'कोई मैनुअल उपलब्ध नहीं' : 'No manual available';
  }

  Widget _composer() {
    final canSend = !_sending && _surveyId != null;
    return Container(
      decoration: const BoxDecoration(
        color: AppColors.surface,
        border: Border(top: BorderSide(color: AppColors.border)),
      ),
      padding: EdgeInsets.fromLTRB(
        Layout.pagePadding,
        Gap.md,
        Layout.pagePadding,
        Gap.md + MediaQuery.viewInsetsOf(context).bottom,
      ),
      child: Center(
        child: ConstrainedBox(
          constraints:
              const BoxConstraints(maxWidth: Layout.maxConversationWidth),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (_inputHint != null)
                Semantics(
                  liveRegion: true,
                  child: Padding(
                    padding: const EdgeInsets.only(bottom: Gap.sm),
                    child: Text(
                      _inputHint!,
                      style: Theme.of(context)
                          .textTheme
                          .bodySmall
                          ?.copyWith(color: AppColors.danger),
                    ),
                  ),
                ),
              Row(
                crossAxisAlignment: CrossAxisAlignment.end,
                children: [
                  Expanded(
                    child: Focus(
                      onKeyEvent: (node, event) {
                        // Enter sends, Shift+Enter starts a new line.
                        if (event is KeyDownEvent &&
                            event.logicalKey == LogicalKeyboardKey.enter &&
                            !HardwareKeyboard.instance.isShiftPressed) {
                          _submit();
                          return KeyEventResult.handled;
                        }
                        return KeyEventResult.ignored;
                      },
                      child: TextField(
                        controller: _input,
                        enabled: canSend,
                        minLines: 1,
                        maxLines: 4,
                        textInputAction: TextInputAction.send,
                        onSubmitted: (_) => _submit(),
                        onChanged: (_) {
                          if (_inputHint != null) {
                            setState(() => _inputHint = null);
                          }
                        },
                        style: Theme.of(context).textTheme.bodyMedium,
                        decoration: InputDecoration(
                          hintText: _composerHint,
                          hintMaxLines: 1,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: Gap.md),
                  _SendButton(
                    enabled: canSend,
                    sending: _sending,
                    onPressed: _submit,
                  ),
                ],
              ),
              const SizedBox(height: Gap.xs),
              Text(
                _language == 'hi'
                    ? 'भेजने के लिए Enter · नई पंक्ति के लिए Shift+Enter'
                    : 'Enter to send · Shift+Enter for a new line',
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ],
          ),
        ),
      ),
    );
  }
}

// ------------------------------------------------------------------- header

class _AppHeader extends StatelessWidget {
  /// Document title/version of the selected survey, or null when no manual is
  /// available. Built from the surveys payload, never from a UI constant.
  final String? manualContext;
  final Widget status;
  final Widget? picker;
  final Widget? language;
  final VoidCallback onSettings;

  const _AppHeader({
    required this.manualContext,
    required this.status,
    required this.picker,
    this.language,
    required this.onSettings,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: const BoxDecoration(
        color: AppColors.surface,
        border: Border(bottom: BorderSide(color: AppColors.border)),
      ),
      padding: const EdgeInsets.fromLTRB(
          Layout.pagePadding, Gap.md, Layout.pagePadding, Gap.md),
      child: Center(
        child: ConstrainedBox(
          constraints:
              const BoxConstraints(maxWidth: Layout.maxConversationWidth),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Container(
                    width: 40,
                    height: 40,
                    decoration: BoxDecoration(
                      color: AppColors.accent.withValues(alpha: 0.10),
                      borderRadius: BorderRadius.circular(Radii.card),
                    ),
                    child: const Icon(Icons.menu_book_outlined,
                        color: AppColors.accent, size: 22),
                  ),
                  const SizedBox(width: Gap.md),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Flexible(
                              child: Text(
                                kAppName,
                                style: Theme.of(context).textTheme.titleMedium,
                                overflow: TextOverflow.ellipsis,
                              ),
                            ),
                            const SizedBox(width: Gap.sm),
                            const _OrgBadge(label: kOrgLabel),
                          ],
                        ),
                        const SizedBox(height: 2),
                        Text(
                          kTagline,
                          style: Theme.of(context).textTheme.bodySmall,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: Gap.sm),
                  status,
                  IconButton(
                    tooltip: 'Backend settings',
                    onPressed: onSettings,
                    icon: const Icon(Icons.settings_outlined),
                  ),
                ],
              ),
              if (picker != null) ...[
                const SizedBox(height: Gap.md),
                Row(
                  children: [
                    const Icon(Icons.assignment_outlined,
                        size: 18, color: AppColors.textSecondary),
                    const SizedBox(width: Gap.sm),
                    Expanded(child: picker!),
                    if (language != null) ...[
                      const SizedBox(width: Gap.sm),
                      language!,
                    ],
                  ],
                ),
                if (manualContext != null) ...[
                  const SizedBox(height: Gap.xs),
                  Tooltip(
                    message: manualContext!,
                    child: Row(
                      children: [
                        const Icon(Icons.description_outlined,
                            size: 14, color: AppColors.textSecondary),
                        const SizedBox(width: Gap.xs),
                        Expanded(
                          child: Text(
                            manualContext!,
                            style: Theme.of(context)
                                .textTheme
                                .bodySmall
                                ?.copyWith(color: AppColors.textSecondary),
                            overflow: TextOverflow.ellipsis,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ],
            ],
          ),
        ),
      ),
    );
  }
}

class _OrgBadge extends StatelessWidget {
  final String label;

  const _OrgBadge({required this.label});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: Gap.sm, vertical: 2),
      decoration: BoxDecoration(
        color: AppColors.primary.withValues(alpha: 0.07),
        borderRadius: BorderRadius.circular(999),
      ),
      child: Text(
        label,
        style: const TextStyle(
          fontSize: 11,
          fontWeight: FontWeight.w700,
          color: AppColors.primary,
          letterSpacing: 0.4,
        ),
      ),
    );
  }
}

/// Compact answer-language selector. "Auto" follows the script of the
/// question; choosing हिंदी answers in Hindi even for an English question.
class _LanguageMenu extends StatelessWidget {
  final String value;
  final bool enabled;
  final ValueChanged<String> onChanged;

  const _LanguageMenu({
    required this.value,
    required this.enabled,
    required this.onChanged,
  });

  static const Map<String, String> _labels = {
    'auto': 'Auto',
    'en': 'English',
    'hi': 'हिंदी',
  };

  @override
  Widget build(BuildContext context) {
    final label = _labels[value] ?? 'Auto';
    return PopupMenuButton<String>(
      enabled: enabled,
      tooltip: 'Answer language',
      initialValue: value,
      onSelected: onChanged,
      itemBuilder: (context) => [
        for (final entry in _labels.entries)
          PopupMenuItem<String>(
            value: entry.key,
            child: Text(entry.value),
          ),
      ],
      child: Container(
        constraints: const BoxConstraints(minHeight: 36),
        padding: const EdgeInsets.symmetric(horizontal: Gap.sm, vertical: 6),
        decoration: BoxDecoration(
          color: AppColors.surface,
          border: Border.all(color: AppColors.border),
          borderRadius: BorderRadius.circular(Radii.card),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.translate_rounded,
                size: 16, color: AppColors.textSecondary),
            const SizedBox(width: Gap.xs),
            Text(
              label,
              style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: AppColors.textPrimary,
                    fontWeight: FontWeight.w600,
                  ),
            ),
            const Icon(Icons.arrow_drop_down_rounded,
                size: 18, color: AppColors.textSecondary),
          ],
        ),
      ),
    );
  }
}

class _StatusChip extends StatelessWidget {
  final IconData icon;
  final Color color;
  final String label;

  const _StatusChip(
      {required this.icon, required this.color, required this.label});

  @override
  Widget build(BuildContext context) {
    return Semantics(
      label: 'Connection $label',
      excludeSemantics: true,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 16, color: color),
          const SizedBox(width: Gap.xs),
          Text(
            label,
            style: TextStyle(fontSize: 12, color: color),
          ),
        ],
      ),
    );
  }
}

class _ConnectionBanner extends StatelessWidget {
  final String message;
  final VoidCallback onRetry;

  const _ConnectionBanner({required this.message, required this.onRetry});

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      color: AppColors.dangerSurface,
      padding: const EdgeInsets.symmetric(
          horizontal: Layout.pagePadding, vertical: Gap.md),
      child: Center(
        child: ConstrainedBox(
          constraints:
              const BoxConstraints(maxWidth: Layout.maxConversationWidth),
          child: Row(
            children: [
              const Icon(Icons.error_outline, color: AppColors.danger, size: 18),
              const SizedBox(width: Gap.sm),
              Expanded(
                child: Text(
                  message,
                  style: Theme.of(context)
                      .textTheme
                      .bodyMedium
                      ?.copyWith(color: AppColors.danger),
                ),
              ),
              TextButton(onPressed: onRetry, child: const Text('Retry')),
            ],
          ),
        ),
      ),
    );
  }
}

// ------------------------------------------------------------------ welcome

class _WelcomeState extends StatelessWidget {
  /// The active survey, or null when the backend has no indexed manual.
  final SurveyInfo? survey;

  /// True while GET /api/v1/surveys is still in flight. Kept separate from
  /// "no manual" so a slow backend is not reported as a missing manual.
  final bool loading;

  /// Set when the survey list could not be fetched (server down or error).
  /// Distinct from a reachable server that has no indexed manual.
  final String? error;
  final List<String> questions;
  final bool hindi;
  final ValueChanged<String> onPick;

  const _WelcomeState({
    required this.survey,
    required this.loading,
    this.error,
    required this.questions,
    required this.hindi,
    required this.onPick,
  });

  @override
  Widget build(BuildContext context) {
    final hasManual = survey != null;
    final heading = loading
        ? (hindi
            ? 'सर्वेक्षण मैनुअल लोड हो रहे हैं…'
            : 'Loading survey manuals…')
        : error != null
            ? (hindi
                ? 'सहायक सर्वर उपलब्ध नहीं है'
                : 'Cannot reach the assistant server')
            : !hasManual
                ? (hindi
                    ? 'कोई सर्वेक्षण मैनुअल उपलब्ध नहीं'
                    : 'No survey manual is available')
                : (hindi
                    ? 'आपके सर्वेक्षण कार्य में मैं कैसे सहायता कर सकता हूँ?'
                    : 'How can I help with your survey work?');
    final subtitle = loading
        ? (hindi
            ? 'सर्वर से उपलब्ध सर्वेक्षण और मैनुअल प्राप्त किए जा रहे हैं।'
            : 'Fetching the surveys and manuals available on the server.')
        : error != null
            ? error!
            : !hasManual
                ? (hindi
                    ? 'सहायक केवल सर्वर पर कॉन्फ़िगर किए गए मैनुअल से उत्तर दे '
                        'सकता है। अपने व्यवस्थापक से मैनुअल उपलब्ध कराने को '
                        'कहें, फिर पृष्ठ पुनः लोड करें।'
                    : 'The assistant can only answer from manuals configured on '
                        'the server. Ask your administrator to make a manual '
                        'available, then reload.')
                : (hindi
                    ? 'क्षेत्रीय प्रक्रियाओं, आंकड़ा संग्रह, रिपोर्टिंग निर्देशों, '
                        'सर्वेक्षण अवधारणाओं, अपवादों और चयनित आधिकारिक मैनुअल '
                        'में शामिल अन्य मार्गदर्शन के बारे में प्रश्न पूछें।'
                    : 'Ask questions about field procedures, data collection, '
                        'reporting instructions, survey concepts, exceptions, '
                        'and other guidance covered by the selected official '
                        'manual.');
    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(Layout.pagePadding),
        child: ConstrainedBox(
          constraints:
              const BoxConstraints(maxWidth: Layout.maxConversationWidth),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const SizedBox(height: Gap.xl),
              Container(
                width: 44,
                height: 44,
                decoration: BoxDecoration(
                  color: AppColors.accent.withValues(alpha: 0.10),
                  borderRadius: BorderRadius.circular(Radii.card),
                ),
                child: const Icon(Icons.forum_outlined,
                    color: AppColors.accent, size: 24),
              ),
              const SizedBox(height: Gap.lg),
              Semantics(
                header: true,
                child: Text(
                  heading,
                  style: Theme.of(context).textTheme.titleLarge,
                ),
              ),
              const SizedBox(height: Gap.sm),
              Text(
                subtitle,
                style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                      color: AppColors.textSecondary,
                    ),
              ),
              if (questions.isNotEmpty) ...[
                const SizedBox(height: Gap.xl),
                Text(hindi ? 'इनमें से एक आज़माएं' : 'Try one of these',
                    style: Theme.of(context).textTheme.labelSmall),
                const SizedBox(height: Gap.md),
                for (final q in questions) ...[
                  _SuggestedQuestion(question: q, onTap: () => onPick(q)),
                  const SizedBox(height: Gap.sm),
                ],
              ],
              if (survey != null) ...[
                const SizedBox(height: Gap.lg),
                _manualCard(context, survey!),
              ],
              const SizedBox(height: Gap.lg),
              Text(
                hindi
                    ? 'आधिकारिक सर्वेक्षण मैनुअल से निर्देश खोजें, समझें और '
                        'सत्यापित करें।'
                    : kSupportingDescription,
                style: Theme.of(context).textTheme.bodySmall,
              ),
              const SizedBox(height: Gap.xs),
              Text(
                hindi
                    ? 'उत्तर केवल स्वीकृत मैनुअल से दिए जाते हैं।'
                    : 'Answers cite the approved manuals only.',
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ],
          ),
        ),
      ),
    );
  }

  /// The selected survey and the document(s) it is answered from, populated
  /// from GET /api/v1/surveys. Nothing here is a per-survey UI constant, so a
  /// newly indexed manual appears with its real title, version and date.
  Widget _manualCard(BuildContext context, SurveyInfo survey) {
    final caption = Theme.of(context)
        .textTheme
        .bodySmall
        ?.copyWith(color: AppColors.textSecondary);
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(Gap.md),
      decoration: BoxDecoration(
        color: AppColors.surface,
        border: Border.all(color: AppColors.border),
        borderRadius: BorderRadius.circular(Radii.card),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(hindi ? 'चयनित मैनुअल' : 'Selected manual',
              style: Theme.of(context).textTheme.labelSmall),
          const SizedBox(height: Gap.xs),
          Text(survey.name, style: Theme.of(context).textTheme.titleSmall),
          if (survey.round.isNotEmpty)
            Text(survey.round, style: caption),
          for (final doc in survey.documents) ...[
            const SizedBox(height: Gap.sm),
            Text(doc.title, style: Theme.of(context).textTheme.bodyMedium),
            if (_documentMeta(doc).isNotEmpty)
              Text(_documentMeta(doc), style: caption),
          ],
        ],
      ),
    );
  }

  String _documentMeta(SurveyDocument doc) {
    final parts = <String>[];
    if (doc.version.isNotEmpty) parts.add(doc.version);
    if (doc.effectiveDate.isNotEmpty) {
      parts.add('effective ${doc.effectiveDate}');
    }
    if (doc.pagesIndexed > 0) parts.add('${doc.pagesIndexed} pages');
    return parts.join(' · ');
  }
}

class _SuggestedQuestion extends StatelessWidget {
  final String question;
  final VoidCallback onTap;

  const _SuggestedQuestion({required this.question, required this.onTap});

  @override
  Widget build(BuildContext context) {
    return Material(
      color: AppColors.surface,
      borderRadius: BorderRadius.circular(Radii.card),
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(Radii.card),
        child: Container(
          constraints:
              const BoxConstraints(minHeight: Layout.minTouchTarget),
          padding: const EdgeInsets.symmetric(
              horizontal: Gap.lg, vertical: Gap.md),
          decoration: BoxDecoration(
            border: Border.all(color: AppColors.border),
            borderRadius: BorderRadius.circular(Radii.card),
          ),
          child: Row(
            children: [
              const Icon(Icons.arrow_forward_rounded,
                  size: 18, color: AppColors.accent),
              const SizedBox(width: Gap.md),
              Expanded(
                child: Text(
                  question,
                  style: Theme.of(context).textTheme.bodyMedium,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

// ------------------------------------------------------------------- thread

class _UserQuestion extends StatelessWidget {
  final String question;

  const _UserQuestion({required this.question});

  @override
  Widget build(BuildContext context) {
    return Align(
      alignment: Alignment.centerRight,
      child: Container(
        margin: const EdgeInsets.only(bottom: Gap.lg),
        padding: const EdgeInsets.symmetric(
            horizontal: Gap.lg, vertical: Gap.md),
        constraints: BoxConstraints(
          maxWidth: MediaQuery.of(context).size.width * 0.82,
        ),
        decoration: BoxDecoration(
          color: AppColors.userBubble,
          borderRadius: const BorderRadius.only(
            topLeft: Radius.circular(Radii.input),
            topRight: Radius.circular(Radii.input),
            bottomLeft: Radius.circular(Radii.input),
            bottomRight: Radius.circular(Gap.xs),
          ),
        ),
        child: Text(
          question,
          style: Theme.of(context).textTheme.bodyMedium,
        ),
      ),
    );
  }
}

class _ErrorCard extends StatelessWidget {
  final String message;
  final String code;
  final bool retryable;
  final VoidCallback onRetry;

  const _ErrorCard({
    required this.message,
    required this.code,
    required this.retryable,
    required this.onRetry,
  });

  bool get _isQueueFull => code == 'queue_full';
  bool get _isTimeout => code == 'queue_timeout' ||
      code == 'request_timeout' ||
      code == 'generation_timeout';

  String get _title {
    if (_isQueueFull) return 'The assistant is busy right now.';
    if (_isTimeout) return 'The request timed out.';
    return "We couldn't retrieve an answer right now. Please try again.";
  }

  IconData get _icon {
    if (_isQueueFull) return Icons.hourglass_top_rounded;
    if (_isTimeout) return Icons.timer_off_rounded;
    return Icons.wifi_off_rounded;
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: Gap.lg),
      padding: const EdgeInsets.all(Gap.lg),
      decoration: BoxDecoration(
        color: AppColors.dangerSurface,
        borderRadius: BorderRadius.circular(Radii.card),
        border: Border.all(
            color: AppColors.danger.withValues(alpha: 0.25)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(_icon, color: AppColors.danger, size: 18),
              const SizedBox(width: Gap.sm),
              Expanded(
                child: Text(
                  _title,
                  style: Theme.of(context)
                      .textTheme
                      .titleSmall
                      ?.copyWith(color: AppColors.danger),
                ),
              ),
            ],
          ),
          const SizedBox(height: Gap.sm),
          Text(message, style: Theme.of(context).textTheme.bodyMedium),
          if (retryable) ...[
            const SizedBox(height: Gap.sm),
            Align(
              alignment: Alignment.centerRight,
              child: TextButton.icon(
                onPressed: onRetry,
                icon: const Icon(Icons.refresh_rounded, size: 18),
                label: const Text('Try again'),
              ),
            ),
          ],
        ],
      ),
    );
  }
}

class _ThinkingRow extends StatelessWidget {
  final AskPhase? phase;
  final int? queuePosition;

  const _ThinkingRow({this.phase, this.queuePosition});

  String get _label {
    switch (phase) {
      case AskPhase.submitted:
        return 'Request submitted…';
      case AskPhase.queued:
        if (queuePosition != null && queuePosition! > 0) {
          return 'Waiting in queue… position $queuePosition';
        }
        return 'Waiting in queue…';
      case AskPhase.processing:
        return 'Processing your question…';
      case null:
        return 'Consulting the manual…';
    }
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      color: AppColors.surface,
      padding: const EdgeInsets.symmetric(
          horizontal: Layout.pagePadding, vertical: Gap.md),
      child: Center(
        child: ConstrainedBox(
          constraints:
              const BoxConstraints(maxWidth: Layout.maxConversationWidth),
          child: Row(
            children: [
              const SizedBox(
                width: 14,
                height: 14,
                child: CircularProgressIndicator(
                    strokeWidth: 2, color: AppColors.accent),
              ),
              const SizedBox(width: Gap.md),
              Expanded(
                child: Text(
                  _label,
                  style: Theme.of(context).textTheme.bodySmall,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _SendButton extends StatelessWidget {
  final bool enabled;
  final bool sending;
  final VoidCallback onPressed;

  const _SendButton({
    required this.enabled,
    required this.sending,
    required this.onPressed,
  });

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      enabled: enabled,
      label: sending ? 'Sending question' : 'Send question',
      excludeSemantics: true,
      child: SizedBox(
        width: Layout.minTouchTarget,
        height: Layout.minTouchTarget,
        child: Material(
          color: enabled ? AppColors.accent : AppColors.border,
          borderRadius: BorderRadius.circular(Radii.input),
          child: InkWell(
            borderRadius: BorderRadius.circular(Radii.input),
            onTap: enabled ? onPressed : null,
            child: Center(
              child: sending
                  ? const SizedBox(
                      width: 18,
                      height: 18,
                      child: CircularProgressIndicator(
                          strokeWidth: 2, color: Colors.white),
                    )
                  : const Tooltip(
                      message: 'Send question',
                      child: Icon(Icons.arrow_upward_rounded,
                          color: Colors.white, size: 20)),
            ),
          ),
        ),
      ),
    );
  }
}

// ------------------------------------------------------------------- answer

/// Renders a response according to its status field (api.md status table).
/// Section labels in the language of the answer.
///
/// A Hindi answer is labelled in Hindi, but the manual's own wording is still
/// shown in English first — it is the approved text — with the labelled Hindi
/// rendering underneath. The label says so instead of passing a machine
/// translation off as the manual.
class _AnswerLabels {
  final String answer;
  final String explanation;
  final String explanationNote;
  final String instruction;
  final String instructionNote;
  final String translationNote;
  final String limitation;
  final String verificationNote;
  final String truncatedTitle;
  final String truncatedBody;
  final String sources;
  final String sourcesNote;
  final String noSources;
  final String abstain;
  final String termOther;
  final String termNotDefined;
  final String conflictTitle;
  final String conflictBody;
  final String evidenceOnlyTitle;
  final String evidenceOnlyBody;

  const _AnswerLabels({
    required this.answer,
    required this.explanation,
    required this.explanationNote,
    required this.instruction,
    required this.instructionNote,
    required this.translationNote,
    required this.limitation,
    required this.verificationNote,
    required this.truncatedTitle,
    required this.truncatedBody,
    required this.sources,
    required this.sourcesNote,
    required this.noSources,
    required this.abstain,
    required this.termOther,
    required this.termNotDefined,
    required this.conflictTitle,
    required this.conflictBody,
    required this.evidenceOnlyTitle,
    required this.evidenceOnlyBody,
  });

  static const en = _AnswerLabels(
    answer: 'Answer',
    explanation: 'Explanation',
    explanationNote: 'Plain language — the assistant’s reading, not the '
        'manual’s own wording.',
    instruction: 'Manual instruction',
    instructionNote: '',
    translationNote: '',
    limitation: 'Limitation',
    verificationNote: 'Verification note',
    truncatedTitle: 'Answer may be incomplete',
    truncatedBody: 'The assistant reached its maximum response length, so this '
        'answer may stop before it is finished. Ask a narrower question, or '
        'check the manual for the complete procedure.',
    sources: 'Sources & Manual References',
    sourcesNote: '',
    noSources: 'No source references were returned for this answer.',
    abstain: 'Not enough evidence in the manual',
    termOther: 'This term is defined in another manual',
    termNotDefined: 'This term is not defined in the indexed manuals',
    conflictTitle: 'Conflicting instructions flagged',
    conflictBody: 'The retrieved sources disagree. The discrepancy is reported '
        'rather than silently resolved — escalate to your supervisor.',
    evidenceOnlyTitle: 'Answer service temporarily unavailable',
    evidenceOnlyBody: 'The assistant could not compose an answer just now. '
        'The manual passages retrieved for this question are shown below — '
        'read them directly, or ask again shortly. If this persists, consult '
        'your supervisor.',
  );

  static const hi = _AnswerLabels(
    answer: 'उत्तर',
    explanation: 'सरल व्याख्या',
    explanationNote: 'सरल भाषा में — यह सहायक की समझ है, मैनुअल का मूल पाठ नहीं।',
    instruction: 'मैनुअल निर्देश',
    instructionNote: 'मूल पाठ (अंग्रेज़ी)',
    translationNote: 'हिंदी अनुवाद · मशीनी अनुवाद',
    limitation: 'सीमा',
    verificationNote: 'सत्यापन टिप्पणी',
    truncatedTitle: 'उत्तर अधूरा हो सकता है',
    truncatedBody: 'सहायक अपनी अधिकतम उत्तर-लंबाई तक पहुँच गया, इसलिए यह उत्तर '
        'पूरा होने से पहले रुक सकता है। अधिक विशिष्ट प्रश्न पूछें, या पूरी '
        'प्रक्रिया के लिए मैनुअल देखें।',
    sources: 'स्रोत और मैनुअल संदर्भ',
    sourcesNote: 'स्रोत अंश स्वीकृत अंग्रेज़ी मैनुअल से यथावत दिए गए हैं।',
    noSources: 'इस उत्तर के लिए कोई स्रोत संदर्भ नहीं मिला।',
    abstain: 'मैनुअल में पर्याप्त प्रमाण नहीं है',
    termOther: 'यह शब्द किसी अन्य मैनुअल में परिभाषित है',
    termNotDefined: 'यह शब्द अनुक्रमित मैनुअल में परिभाषित नहीं है',
    conflictTitle: 'परस्पर विरोधी निर्देश चिह्नित',
    conflictBody: 'प्राप्त स्रोत एक-दूसरे से मेल नहीं खाते। अंतर को छिपाया नहीं '
        'गया — अपने पर्यवेक्षक से संपर्क करें।',
    evidenceOnlyTitle: 'उत्तर सेवा अभी उपलब्ध नहीं है',
    evidenceOnlyBody: 'सहायक अभी उत्तर तैयार नहीं कर सका। इस प्रश्न के लिए '
        'प्राप्त मैनुअल अंश नीचे दिए गए हैं — उन्हें सीधे पढ़ें, या थोड़ी देर '
        'बाद फिर पूछें। समस्या बनी रहे तो अपने पर्यवेक्षक से संपर्क करें।',
  );
}

class _AnswerCard extends StatefulWidget {
  final AskResponse response;

  const _AnswerCard({required this.response});

  @override
  State<_AnswerCard> createState() => _AnswerCardState();
}

class _AnswerCardState extends State<_AnswerCard> {
  /// Source cards the user has opened (PRD FR-07: collapsed by default,
  /// independently expandable).
  final Set<int> _expanded = {};
  final Map<int, GlobalKey> _sourceKeys = {};

  void _toggle(int id) {
    setState(() {
      if (!_expanded.remove(id)) _expanded.add(id);
    });
  }

  /// Open a source and bring it into view - used by the inline [n] markers.
  void _reveal(int id) {
    setState(() => _expanded.add(id));
    WidgetsBinding.instance.addPostFrameCallback((_) {
      final key = _sourceKeys[id];
      final ctx = key?.currentContext;
      if (ctx == null) return;
      Scrollable.ensureVisible(
        ctx,
        duration: const Duration(milliseconds: 250),
        alignment: 0.1,
      );
    });
  }

  @override
  Widget build(BuildContext context) {
    final response = widget.response;
    final view = AnswerView.fromResponse(response);
    final labels = view.isHindi ? _AnswerLabels.hi : _AnswerLabels.en;
    final children = <Widget>[];

    if (response.isAbstained) {
      children.add(_notice(
        context,
        icon: Icons.help_outline,
        surface: AppColors.warningSurface,
        foreground: AppColors.warning,
        title: _abstentionTitle(response, labels),
        body: view.hasLimitation
            ? view.limitation
            : 'The approved manuals do not contain enough information to '
                'answer this question.',
      ));
    } else if (response.isConflict) {
      children.add(_notice(
        context,
        icon: Icons.compare_arrows_rounded,
        surface: AppColors.dangerSurface,
        foreground: AppColors.danger,
        title: labels.conflictTitle,
        body: labels.conflictBody,
      ));
      if (view.hasExplanation) {
        children.add(_section(context, labels.explanation, view.explanation,
            citations: view.sources, onCite: _reveal));
      }
    } else if (response.isEvidenceOnly) {
      // Generation failed over to evidence only: show the notice and the
      // retrieved manual passages, never a made-up answer.
      children.add(_notice(
        context,
        icon: Icons.cloud_off_rounded,
        surface: AppColors.warningSurface,
        foreground: AppColors.warning,
        title: labels.evidenceOnlyTitle,
        body: view.hasLimitation ? view.limitation : labels.evidenceOnlyBody,
      ));
      children.add(_sources(context, view, labels));
    } else {
      if (view.hasDirectAnswer) {
        children.add(_heading(context, labels.answer));
        children.add(_citedText(
          context,
          view.directAnswer,
          citations: view.sources,
          onCite: _reveal,
        ));
      }
      if (view.hasExplanation) {
        children.add(_heading(context, labels.explanation));
        children.add(_caption(context, labels.explanationNote));
        children.add(_citedText(
          context,
          view.explanation,
          citations: view.sources,
          onCite: _reveal,
        ));
      }
      if (view.hasInstruction) {
        children.add(_heading(context, labels.instruction));
        if (view.isHindi && labels.instructionNote.isNotEmpty) {
          children.add(_caption(context, labels.instructionNote));
        }
        children.add(_citedText(
          context,
          view.instruction,
          citations: view.sources,
          onCite: _reveal,
        ));
        if (view.hasInstructionHindi) {
          children.add(_translationBlock(
            context,
            labels.translationNote,
            view.instructionHindi,
            view.sources,
          ));
        }
      }
      // The answer is the primary content. A qualification or limitation is a
      // secondary caveat, so it is rendered as a quiet note below the answer
      // instead of the high-emphasis warning box used for abstentions.
      if (response.warnings.contains('answer_truncated')) {
        children.add(_subtleNote(
          context,
          icon: Icons.content_cut_rounded,
          title: labels.truncatedTitle,
          body: labels.truncatedBody,
        ));
      }
      if (view.hasLimitation) {
        final verification = response.warnings
                .contains('claim_partially_supported') ||
            response.warnings.contains('answer_contains_unverified_details');
        children.add(_subtleNote(
          context,
          icon: Icons.info_outline_rounded,
          title: verification ? labels.verificationNote : labels.limitation,
          body: view.limitation,
        ));
      }
      children.add(_sources(context, view, labels));
    }

    // Do not repeat the internal codes for warnings already rendered above as
    // human-readable notes.
    const explainedWarnings = {
      'claim_partially_supported',
      'claim_removed_unsupported',
      'answer_contains_unverified_details',
      'unsupported_core_claim',
      'unsupported_claim',
      'validation_failed',
      'citation_mismatch',
      // Internal Stage-1 audit codes. They are useful in provenance, but a
      // field official should not see them as chips on an answer that is
      // being shown; the limitation note already explains any qualification.
      'no_citations_in_answer',
      'citation_reassigned',
      'negation_mismatch',
      'number_mismatch',
      'date_mismatch',
      'unit_mismatch',
      'acronym_mismatch',
      'instruction_not_verbatim',
      'empty_answer',
      'malformed_answer_format',
    };
    // The explicit truncation note is only rendered for an answered response;
    // for an abstention or evidence-only reply the raw code is the only signal.
    final truncationExplained = !response.isAbstained &&
        !response.isConflict &&
        !response.isEvidenceOnly;
    final otherWarnings = [
      for (final w in response.warnings)
        if (!explainedWarnings.contains(w) &&
            !w.startsWith('citation_mismatch[') &&
            !(truncationExplained && w == 'answer_truncated'))
          w,
    ];
    if (otherWarnings.isNotEmpty) {
      children.add(Padding(
        padding: const EdgeInsets.only(top: Gap.md),
        child: Wrap(
          spacing: Gap.sm,
          runSpacing: Gap.xs,
          children: [
            for (final w in otherWarnings)
              Container(
                padding: const EdgeInsets.symmetric(
                    horizontal: Gap.sm, vertical: 3),
                decoration: BoxDecoration(
                  color: AppColors.pageBackground,
                  borderRadius: BorderRadius.circular(999),
                  border: Border.all(color: AppColors.border),
                ),
                child: Text(w,
                    style: const TextStyle(
                        fontSize: 11, color: AppColors.textSecondary)),
              ),
          ],
        ),
      ));
    }

    final p = response.provenance;
    if (p != null) {
      children.add(Padding(
        padding: const EdgeInsets.only(top: Gap.md),
        child: Text(
          'model ${p.llm} · prompt ${p.promptVersion} · index '
          '${p.indexVersion}',
          style: Theme.of(context).textTheme.bodySmall,
        ),
      ));
    }

    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: Gap.xl),
      padding: const EdgeInsets.all(Gap.lg),
      decoration: BoxDecoration(
        color: AppColors.surface,
        borderRadius: BorderRadius.circular(Radii.card),
        border: Border.all(color: AppColors.border),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: children,
      ),
    );
  }

  String _abstentionTitle(AskResponse response, _AnswerLabels labels) {
    if (response.warnings.contains('term_defined_in_other_survey')) {
      return labels.termOther;
    }
    if (response.warnings.contains('term_not_defined')) {
      return labels.termNotDefined;
    }
    return labels.abstain;
  }

  Widget _heading(BuildContext context, String text) => Padding(
        padding: const EdgeInsets.only(top: Gap.md, bottom: Gap.sm),
        child: Semantics(
          header: true,
          child: Text(text, style: Theme.of(context).textTheme.titleSmall),
        ),
      );

  /// Small caption above a block, e.g. "original wording (English)".
  Widget _caption(BuildContext context, String text) => Padding(
        padding: const EdgeInsets.only(bottom: Gap.xs),
        child: Text(
          text,
          style: Theme.of(context).textTheme.labelSmall,
        ),
      );

  /// The labelled Hindi rendering of the quoted manual rule. Visually separate
  /// from the quotation so it is never mistaken for the manual's own wording.
  Widget _translationBlock(
    BuildContext context,
    String label,
    String text,
    List<SourceView> citations,
  ) {
    return Container(
      margin: const EdgeInsets.only(top: Gap.sm),
      padding: const EdgeInsets.all(Gap.md),
      decoration: BoxDecoration(
        color: AppColors.pageBackground,
        border: Border.all(color: AppColors.border),
        borderRadius: BorderRadius.circular(Radii.card),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(Icons.translate_rounded,
                  size: 14, color: AppColors.textSecondary),
              const SizedBox(width: Gap.xs),
              Flexible(
                child: Text(
                  label,
                  style: Theme.of(context).textTheme.labelSmall,
                ),
              ),
            ],
          ),
          const SizedBox(height: Gap.xs),
          _citedText(context, text, citations: citations, onCite: _reveal),
        ],
      ),
    );
  }

  Widget _section(
    BuildContext context,
    String label,
    String body, {
    List<SourceView> citations = const [],
    ValueChanged<int>? onCite,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        _heading(context, label),
        _citedText(context, body, citations: citations, onCite: onCite),
      ],
    );
  }

  /// Answer text with the backend's inline [n] markers turned into links to
  /// the source cards.
  Widget _citedText(
    BuildContext context,
    String text, {
    List<SourceView> citations = const [],
    ValueChanged<int>? onCite,
  }) {
    return _CitedText(
      text: text,
      citations: citations,
      onCite: onCite,
    );
  }

  /// A low-emphasis note for a qualified or incomplete answer. The answer
  /// itself stays the primary content; this caveat is readable without
  /// competing with it (unlike [_notice], which is for abstentions and
  /// conflicts where there is no answer to show).
  Widget _subtleNote(
    BuildContext context, {
    required IconData icon,
    required String title,
    required String body,
  }) {
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(top: Gap.sm, bottom: Gap.md),
      padding: const EdgeInsets.all(Gap.md),
      decoration: BoxDecoration(
        color: AppColors.pageBackground,
        borderRadius: BorderRadius.circular(Radii.card),
        border: Border.all(color: AppColors.border),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(icon, color: AppColors.textSecondary, size: 16),
          const SizedBox(width: Gap.sm),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: Theme.of(context).textTheme.labelSmall?.copyWith(
                        color: AppColors.textSecondary,
                        fontWeight: FontWeight.w700,
                      ),
                ),
                const SizedBox(height: 2),
                Text(
                  body,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                        color: AppColors.textSecondary,
                      ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _notice(
    BuildContext context, {
    required IconData icon,
    required Color surface,
    required Color foreground,
    required String title,
    required String body,
  }) {
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: Gap.md),
      padding: const EdgeInsets.all(Gap.md),
      decoration: BoxDecoration(
        color: surface,
        borderRadius: BorderRadius.circular(Radii.card),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(icon, color: foreground, size: 20),
          const SizedBox(width: Gap.md),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(title,
                    style: Theme.of(context)
                        .textTheme
                        .titleSmall
                        ?.copyWith(color: foreground)),
                const SizedBox(height: Gap.xs),
                Text(body, style: Theme.of(context).textTheme.bodyMedium),
              ],
            ),
          ),
        ],
      ),
    );
  }

  /// The expandable source cards (PRD FR-07).
  Widget _sources(BuildContext context, AnswerView view, _AnswerLabels labels) {
    final children = <Widget>[
      Padding(
        padding: const EdgeInsets.only(top: Gap.lg, bottom: Gap.sm),
        child: Semantics(
          header: true,
          child: Text(labels.sources,
              style: Theme.of(context).textTheme.titleSmall),
        ),
      ),
    ];

    if (labels.sourcesNote.isNotEmpty) {
      children.add(Padding(
        padding: const EdgeInsets.only(bottom: Gap.sm),
        child: Text(labels.sourcesNote,
            style: Theme.of(context).textTheme.bodySmall),
      ));
    }

    if (view.hasReference) {
      children.add(Padding(
        padding: const EdgeInsets.only(bottom: Gap.md),
        child: Text(view.reference,
            style: Theme.of(context).textTheme.bodySmall),
      ));
    }

    if (!view.hasSources) {
      children.add(Text(
        labels.noSources,
        style: Theme.of(context).textTheme.bodySmall,
      ));
      return Column(
          crossAxisAlignment: CrossAxisAlignment.start, children: children);
    }

    for (final source in view.sources) {
      children.add(_SourceCard(
        key: _sourceKeys.putIfAbsent(source.id, GlobalKey.new),
        source: source,
        expanded: _expanded.contains(source.id),
        onToggle: () => _toggle(source.id),
      ));
      children.add(const SizedBox(height: Gap.sm));
    }
    return Column(
        crossAxisAlignment: CrossAxisAlignment.start, children: children);
  }
}

/// A single source card. Collapsed by default; clicking opens the passage
/// the answer was drawn from.
class _SourceCard extends StatelessWidget {
  final SourceView source;
  final bool expanded;
  final VoidCallback onToggle;

  const _SourceCard({
    super.key,
    required this.source,
    required this.expanded,
    required this.onToggle,
  });

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      expanded: expanded,
      label: 'Source ${source.id}: ${source.documentTitle}',
      child: Material(
        color: AppColors.surface,
        borderRadius: BorderRadius.circular(Radii.card),
        child: InkWell(
          onTap: onToggle,
          borderRadius: BorderRadius.circular(Radii.card),
          child: Container(
            width: double.infinity,
            padding: const EdgeInsets.all(Gap.md),
            decoration: BoxDecoration(
              border: Border.all(color: AppColors.border),
              borderRadius: BorderRadius.circular(Radii.card),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Icon(Icons.description_outlined,
                        size: 18, color: AppColors.accent),
                    const SizedBox(width: Gap.sm),
                    Expanded(
                      child: Text(
                        source.documentTitle,
                        style: Theme.of(context).textTheme.titleSmall,
                      ),
                    ),
                    const SizedBox(width: Gap.sm),
                    Text(
                      '[${source.id}]',
                      style: Theme.of(context).textTheme.labelSmall,
                    ),
                    Icon(
                      expanded ? Icons.expand_less : Icons.expand_more,
                      size: 20,
                      color: AppColors.textSecondary,
                    ),
                  ],
                ),
                if (source.location.isNotEmpty) ...[
                  const SizedBox(height: Gap.xs),
                  Text(source.location,
                      style: Theme.of(context).textTheme.bodySmall),
                ],
                if (source.page != null) ...[
                  const SizedBox(height: 2),
                  Text('Page ${source.page}',
                      style: Theme.of(context).textTheme.bodySmall),
                ],
                if (expanded) ...[
                  const Divider(height: Gap.xl),
                  Text('Supporting passage',
                      style: Theme.of(context).textTheme.labelSmall),
                  const SizedBox(height: Gap.xs),
                  Text(
                    source.hasPassage
                        ? source.passage
                        : 'The backend returned no passage text for this '
                            'source.',
                    style: Theme.of(context).textTheme.bodyMedium,
                  ),
                  if (source.chunkId.isNotEmpty) ...[
                    const SizedBox(height: Gap.sm),
                    Text('Document id: ${source.chunkId}',
                        style: Theme.of(context).textTheme.bodySmall),
                  ],
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }
}

/// Answer text in which the inline [n] markers link to the source they
/// refer to. The markers are the backend's own; nothing is added here.
class _CitedText extends StatefulWidget {
  final String text;
  final List<SourceView> citations;
  final ValueChanged<int>? onCite;

  const _CitedText({
    required this.text,
    required this.citations,
    this.onCite,
  });

  @override
  State<_CitedText> createState() => _CitedTextState();
}

class _CitedTextState extends State<_CitedText> {
  static final _marker = RegExp(r'\[(\d{1,2})\]');
  final List<TapGestureRecognizer> _recognizers = [];

  @override
  void dispose() {
    _disposeRecognizers();
    super.dispose();
  }

  void _disposeRecognizers() {
    for (final r in _recognizers) {
      r.dispose();
    }
    _recognizers.clear();
  }

  SourceView? _sourceFor(int id) {
    for (final s in widget.citations) {
      if (s.id == id) return s;
    }
    return null;
  }

  @override
  Widget build(BuildContext context) {
    _disposeRecognizers();

    final base = Theme.of(context).textTheme.bodyMedium ?? const TextStyle();
    final linkStyle = base.copyWith(
      color: AppColors.accent,
      fontWeight: FontWeight.w700,
    );

    final spans = <TextSpan>[];
    var last = 0;
    for (final m in _marker.allMatches(widget.text)) {
      if (m.start > last) {
        spans.add(TextSpan(text: widget.text.substring(last, m.start)));
      }
      final id = int.parse(m.group(1)!);
      final source = _sourceFor(id);
      if (source == null) {
        // No matching source: show the marker as plain text rather than
        // inventing a link.
        spans.add(TextSpan(text: m.group(0)));
      } else {
        final recognizer = TapGestureRecognizer()
          ..onTap = () {
            WidgetsBinding.instance.addPostFrameCallback((_) {
              if (mounted) widget.onCite?.call(id);
            });
          };
        _recognizers.add(recognizer);
        spans.add(TextSpan(
          text: m.group(0),
          style: linkStyle,
          recognizer: recognizer,
        ));
      }
      last = m.end;
    }
    if (last < widget.text.length) {
      spans.add(TextSpan(text: widget.text.substring(last)));
    }

    return Text.rich(TextSpan(style: base, children: spans));
  }
}
