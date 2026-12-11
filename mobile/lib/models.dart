// Data models for the MoSPI backend API contract (docs/api.md).
// Fields mirror the documented JSON exactly; unknown fields are ignored.

class SurveyDocument {
  final String documentId;
  final String title;
  final String version;
  final String effectiveDate;
  final int pagesIndexed;

  const SurveyDocument({
    required this.documentId,
    required this.title,
    required this.version,
    required this.effectiveDate,
    required this.pagesIndexed,
  });

  factory SurveyDocument.fromJson(Map<String, dynamic> j) => SurveyDocument(
        documentId: j['document_id'] as String? ?? '',
        title: j['title'] as String? ?? '',
        version: j['version'] as String? ?? '',
        effectiveDate: j['effective_date'] as String? ?? '',
        pagesIndexed: j['pages_indexed'] as int? ?? 0,
      );
}

/// One entry of GET /api/v1/surveys (docs/api.md §2, FR-10 picker data).
class SurveyInfo {
  final String surveyId;
  final String name;
  final String round;
  final int pagesTotal;
  final List<SurveyDocument> documents;

  const SurveyInfo({
    required this.surveyId,
    required this.name,
    required this.round,
    required this.pagesTotal,
    required this.documents,
  });

  factory SurveyInfo.fromJson(Map<String, dynamic> j) => SurveyInfo(
        surveyId: j['survey_id'] as String,
        name: j['name'] as String? ?? j['survey_id'] as String,
        round: j['round'] as String? ?? '',
        pagesTotal: j['pages_total'] as int? ?? 0,
        documents: [
          for (final d in (j['documents'] as List? ?? const []))
            SurveyDocument.fromJson(d as Map<String, dynamic>)
        ],
      );

  String get label => round.isEmpty ? name : '$name ($round)';
}

class Citation {
  final int citationId;
  final String documentTitle;
  final String documentVersion;
  final String section;
  final int? page;
  final String snippet;
  final double? retrievalScore;
  final String chunkId;

  const Citation({
    required this.citationId,
    required this.documentTitle,
    required this.documentVersion,
    required this.section,
    this.page,
    required this.snippet,
    this.retrievalScore,
    required this.chunkId,
  });

  factory Citation.fromJson(Map<String, dynamic> j) => Citation(
        citationId: j['citation_id'] as int? ?? 0,
        documentTitle: j['document_title'] as String? ?? '',
        documentVersion: j['document_version'] as String? ?? '',
        section: j['section'] as String? ?? '',
        page: j['page'] as int?,
        snippet: j['snippet'] as String? ?? '',
        retrievalScore: (j['retrieval_score'] as num?)?.toDouble(),
        chunkId: j['chunk_id'] as String? ?? '',
      );
}

class AnswerText {
  final String situation;
  final String instruction;
  /// The Hindi rendering of [instruction] when the answer is in Hindi. The
  /// English [instruction] stays authoritative (it is the manual's own wording).
  final String instructionHi;
  final String application;
  final String sourceSummary;
  final String limitation;

  const AnswerText({
    required this.situation,
    required this.instruction,
    required this.instructionHi,
    required this.application,
    required this.sourceSummary,
    required this.limitation,
  });

  factory AnswerText.fromJson(Map<String, dynamic> j) => AnswerText(
        situation: j['situation'] as String? ?? '',
        instruction: j['instruction'] as String? ?? '',
        instructionHi: j['instruction_hi'] as String? ?? '',
        application: j['application'] as String? ?? '',
        sourceSummary: j['source_summary'] as String? ?? '',
        limitation: j['limitation'] as String? ?? '',
      );
}

class Provenance {
  final String surveyId;
  final String indexVersion;
  final String llm;
  final String embeddings;
  final String promptVersion;
  /// "en" | "hi" — the language the answer was delivered in.
  final String answerLanguage;
  /// "en" | "hi" | "hi-Latn" — what the question was detected as.
  final String questionLanguage;
  /// "machine" when the Hindi text is a machine translation of the grounded
  /// English answer; empty otherwise.
  final String translation;
  final Map<String, int?> latencyMs;

  const Provenance({
    required this.surveyId,
    required this.indexVersion,
    required this.llm,
    required this.embeddings,
    required this.promptVersion,
    required this.answerLanguage,
    required this.questionLanguage,
    required this.translation,
    required this.latencyMs,
  });

  factory Provenance.fromJson(Map<String, dynamic> j) {
    final raw = (j['latency_ms'] as Map<String, dynamic>? ?? {});
    return Provenance(
      surveyId: j['survey_id'] as String? ?? '',
      indexVersion: j['index_version'] as String? ?? '',
      llm: j['llm'] as String? ?? '',
      embeddings: j['embeddings'] as String? ?? '',
      promptVersion: j['prompt_version'] as String? ?? '',
      answerLanguage: j['answer_language'] as String? ?? 'en',
      questionLanguage: j['question_language'] as String? ?? 'en',
      translation: j['translation'] as String? ?? '',
      latencyMs: raw.map((k, v) => MapEntry(k, (v as num?)?.toInt())),
    );
  }
}

/// A /ask response, whatever its status (all are HTTP 200 — see docs/api.md).
class AskResponse {
  /// "answered" | "insufficient_evidence" | "conflicting_evidence" |
  /// "evidence_only" | "error"
  final String status;
  final AnswerText answer;
  final List<Citation> citations;
  final List<String> warnings;
  final Provenance? provenance;

  const AskResponse({
    required this.status,
    required this.answer,
    required this.citations,
    required this.warnings,
    this.provenance,
  });

  factory AskResponse.fromJson(Map<String, dynamic> j) => AskResponse(
        status: j['status'] as String? ?? 'error',
        answer: AnswerText.fromJson(j['answer'] as Map<String, dynamic>? ?? {}),
        citations: [
          for (final c in (j['citations'] as List? ?? const []))
            Citation.fromJson(c as Map<String, dynamic>)
        ],
        warnings: [
          for (final w in (j['warnings'] as List? ?? const [])) w.toString()
        ],
        provenance: j['provenance'] == null
            ? null
            : Provenance.fromJson(j['provenance'] as Map<String, dynamic>),
      );

  bool get isAnswered => status == 'answered';
  bool get isConflict => status == 'conflicting_evidence';
  bool get isAbstained => status == 'insufficient_evidence';
  /// Generation was unavailable; the payload carries retrieved passages only.
  bool get isEvidenceOnly => status == 'evidence_only';
}

/// Non-2xx response: the error envelope of docs/api.md §5.
class ApiException implements Exception {
  final int statusCode;
  final String code;
  final String message;
  final bool retryable;

  const ApiException({
    required this.statusCode,
    required this.code,
    required this.message,
    required this.retryable,
  });

  @override
  String toString() => message;
}
