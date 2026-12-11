// Presentation adapter: maps a backend response into view data.
//
// The response is the single source of truth (PRD 1.2, 6.2). This adapter
// only decides what is *shown*:
//
//   * a field that carries no information (empty, "NONE", "null") is dropped
//     instead of being displayed;
//   * the answer is mapped onto the sections the UI shows, in reading order:
//     direct answer, explanation, manual quotation, limitation, sources;
//   * citations keep the identifiers the backend supplied.
//
// The original response stays available on the view (and on the model), so
// nothing is lost and nothing is invented. No request or response field is
// changed here.

import 'models.dart';

/// True when a field carries something worth showing.
bool isMeaningful(String? value) {
  if (value == null) return false;
  final v = value.trim();
  if (v.isEmpty) return false;
  switch (v.toUpperCase()) {
    case 'NONE':
    case 'N/A':
    case 'NULL':
    case 'UNDEFINED':
    case 'UNKNOWN':
    case '-':
      return false;
    default:
      return true;
  }
}

/// One source card in the "Sources & Manual References" section.
class SourceView {
  final int id;
  final String documentTitle;
  final String documentVersion;
  final String chapter;
  final String section;
  final int? page;
  final String passage;
  final String chunkId;
  final double? score;

  const SourceView({
    required this.id,
    required this.documentTitle,
    required this.documentVersion,
    required this.chapter,
    required this.section,
    required this.page,
    required this.passage,
    required this.chunkId,
    required this.score,
  });

  factory SourceView.fromCitation(Citation c) {
    // The backend sends the location as "chapter > section"; split it for
    // display without inventing anything (a front-matter chunk has no
    // chapter, so the whole string is kept as the section).
    final parts = c.section.split(' > ');
    final chapter = parts.length > 1 ? parts.first : '';
    final section = parts.length > 1 ? parts.sublist(1).join(' > ') : c.section;
    return SourceView(
      id: c.citationId,
      documentTitle: c.documentTitle,
      documentVersion: c.documentVersion,
      chapter: chapter,
      section: section,
      page: c.page,
      passage: c.snippet,
      chunkId: c.chunkId,
      score: c.retrievalScore,
    );
  }

  /// "Chapter I · Section 1.2" - empty when the backend gave no location.
  String get location {
    final bits = <String>[
      if (chapter.isNotEmpty) chapter,
      if (section.isNotEmpty) section,
    ];
    return bits.join('  ·  ');
  }

  bool get hasPassage => passage.trim().isNotEmpty;
}

/// The answer as the UI shows it.
class AnswerView {
  /// The direct answer (the backend's "situation" field, prompted as ANSWER).
  final String directAnswer;
  /// The plain-language explanation (the backend's "application" field).
  final String explanation;
  /// The manual's own rule, quoted by the backend and verified against the
  /// retrieved passage before it is shown as a quotation.
  final String instruction;
  /// The labelled Hindi rendering of [instruction], when the answer is Hindi.
  /// The English original stays on the card above it.
  final String instructionHindi;
  /// A caveat, shown only when it says something.
  final String limitation;
  /// The backend's own reference line, built from citation metadata, e.g.
  /// "[1] Consumer Price Index (CPI) - New Series ..., Chapter I: Introduction
  /// > 1.5, printed p. 2".
  final String reference;
  final List<SourceView> sources;
  /// True when the backend delivered the answer in Hindi.
  final bool isHindi;
  /// True when the Hindi text is a machine translation of a grounded English
  /// answer (always the case today) — the UI labels it rather than passing it
  /// off as the manual's wording.
  final bool machineTranslation;

  const AnswerView({
    required this.directAnswer,
    required this.explanation,
    required this.instruction,
    required this.instructionHindi,
    required this.limitation,
    required this.reference,
    required this.sources,
    required this.isHindi,
    required this.machineTranslation,
  });

  factory AnswerView.fromResponse(AskResponse response) {
    final a = response.answer;
    final provenance = response.provenance;
    final isHindi = provenance?.answerLanguage == 'hi';
    return AnswerView(
      directAnswer: isMeaningful(a.situation) ? a.situation.trim() : '',
      explanation: isMeaningful(a.application) ? a.application.trim() : '',
      instruction: isMeaningful(a.instruction) ? a.instruction.trim() : '',
      instructionHindi:
          isMeaningful(a.instructionHi) ? a.instructionHi.trim() : '',
      limitation: isMeaningful(a.limitation) ? a.limitation.trim() : '',
      reference: isMeaningful(a.sourceSummary) ? a.sourceSummary.trim() : '',
      sources: [for (final c in response.citations) SourceView.fromCitation(c)],
      isHindi: isHindi,
      machineTranslation: isHindi && provenance?.translation == 'machine',
    );
  }

  bool get hasDirectAnswer => directAnswer.isNotEmpty;
  bool get hasExplanation => explanation.isNotEmpty;
  bool get hasInstruction => instruction.isNotEmpty;
  bool get hasInstructionHindi => instructionHindi.isNotEmpty;
  bool get hasLimitation => limitation.isNotEmpty;
  bool get hasReference => reference.isNotEmpty;
  bool get hasSources => sources.isNotEmpty;
}
