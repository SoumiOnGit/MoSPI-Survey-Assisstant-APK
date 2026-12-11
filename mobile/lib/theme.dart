// Design tokens and theme for the field assistant client.
//
// The tokens follow the UI redesign PRD (section 3.2): a restrained,
// professional palette, a 4/8/12/16/24/32 spacing scale, small radii and
// no heavy shadows. Everything is expressed as constants so the whole app
// stays visually consistent and a theme change is a one-file change.

import 'package:flutter/material.dart';

/// Colour tokens (PRD 3.2).
class AppColors {
  const AppColors._();

  static const Color primary = Color(0xFF12304A); // deep navy
  static const Color accent = Color(0xFF176B75); // teal
  static const Color pageBackground = Color(0xFFF7F9FC);
  static const Color surface = Color(0xFFFFFFFF);
  static const Color textPrimary = Color(0xFF253746);
  static const Color textSecondary = Color(0xFF697B8B);
  static const Color border = Color(0xFFE1E8EF);
  static const Color userBubble = Color(0xFFE5EFFB);

  // Status colours. Each is paired with an icon and a label, never used as
  // the only signal (PRD FR-12).
  static const Color warning = Color(0xFF8A6100);
  static const Color warningSurface = Color(0xFFFFF4D6);
  static const Color danger = Color(0xFFB00020);
  static const Color dangerSurface = Color(0xFFFFE4E4);
  static const Color success = Color(0xFF1B6B4A);
}

/// Spacing scale (PRD 3.2).
class Gap {
  const Gap._();

  static const double xs = 4;
  static const double sm = 8;
  static const double md = 12;
  static const double lg = 16;
  static const double xl = 24;
  static const double xxl = 32;
}

/// Corner radii (PRD 3.2).
class Radii {
  const Radii._();

  static const double card = 12;
  static const double input = 16;
}

/// Layout constants.
class Layout {
  const Layout._();

  /// Conversation width on wide screens (PRD FR-11: 800-960 px).
  static const double maxConversationWidth = 900;

  /// Horizontal page padding on phones (PRD FR-11).
  static const double pagePadding = 16;

  /// Minimum comfortable touch target (PRD FR-11).
  static const double minTouchTarget = 44;
}

ThemeData buildAppTheme() {
  const scheme = ColorScheme(
    brightness: Brightness.light,
    primary: AppColors.primary,
    onPrimary: Colors.white,
    secondary: AppColors.accent,
    onSecondary: Colors.white,
    error: AppColors.danger,
    onError: Colors.white,
    surface: AppColors.surface,
    onSurface: AppColors.textPrimary,
  );

  final base = ThemeData(
    useMaterial3: true,
    colorScheme: scheme,
    scaffoldBackgroundColor: AppColors.pageBackground,
    fontFamily: 'Roboto', // the project typeface; Inter is not bundled
  );

  return base.copyWith(
    textTheme: base.textTheme.copyWith(
      titleLarge: const TextStyle(
        fontSize: 20,
        fontWeight: FontWeight.w700,
        color: AppColors.textPrimary,
        height: 1.25,
      ),
      titleMedium: const TextStyle(
        fontSize: 17,
        fontWeight: FontWeight.w700,
        color: AppColors.textPrimary,
        height: 1.3,
      ),
      titleSmall: const TextStyle(
        fontSize: 15,
        fontWeight: FontWeight.w700,
        color: AppColors.textPrimary,
      ),
      bodyLarge: const TextStyle(
        fontSize: 16,
        color: AppColors.textPrimary,
        height: 1.45,
      ),
      bodyMedium: const TextStyle(
        fontSize: 15,
        color: AppColors.textPrimary,
        height: 1.45,
      ),
      bodySmall: const TextStyle(
        fontSize: 13,
        color: AppColors.textSecondary,
        height: 1.4,
      ),
      labelLarge: const TextStyle(
        fontSize: 14,
        fontWeight: FontWeight.w600,
        color: AppColors.textPrimary,
      ),
      labelSmall: const TextStyle(
        fontSize: 12,
        fontWeight: FontWeight.w600,
        color: AppColors.textSecondary,
        letterSpacing: 0.3,
      ),
    ),
    dividerTheme: const DividerThemeData(
      color: AppColors.border,
      space: 1,
      thickness: 1,
    ),
    cardTheme: CardThemeData(
      color: AppColors.surface,
      elevation: 0,
      margin: EdgeInsets.zero,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(Radii.card),
        side: const BorderSide(color: AppColors.border),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: AppColors.surface,
      hintStyle: const TextStyle(color: AppColors.textSecondary, fontSize: 15),
      contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(Radii.input),
        borderSide: const BorderSide(color: AppColors.border),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(Radii.input),
        borderSide: const BorderSide(color: AppColors.border),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(Radii.input),
        borderSide: const BorderSide(color: AppColors.accent, width: 1.6),
      ),
      errorBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(Radii.input),
        borderSide: const BorderSide(color: AppColors.danger),
      ),
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: FilledButton.styleFrom(
        backgroundColor: AppColors.accent,
        foregroundColor: Colors.white,
        minimumSize: const Size(0, Layout.minTouchTarget),
        padding: const EdgeInsets.symmetric(horizontal: 20),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(Radii.input),
        ),
        textStyle: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600),
      ),
    ),
    textButtonTheme: TextButtonThemeData(
      style: TextButton.styleFrom(
        foregroundColor: AppColors.accent,
        minimumSize: const Size(0, Layout.minTouchTarget),
        textStyle: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600),
      ),
    ),
    tooltipTheme: const TooltipThemeData(
      decoration: BoxDecoration(
        color: AppColors.primary,
        borderRadius: BorderRadius.all(Radius.circular(6)),
      ),
      textStyle: TextStyle(color: Colors.white, fontSize: 12),
    ),
  );
}
