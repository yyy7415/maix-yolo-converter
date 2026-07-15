from __future__ import annotations


def theme_tokens(mode: str) -> dict[str, str]:
    if mode == "day":
        return {
            "bg": "#f5f0e6", "bg_alt": "#ece3d5", "panel": "#ebe1d2", "panel_alt": "#f7efe3",
            "card": "#fffaf1", "card_alt": "#f3e8d9", "input": "#fffdf8", "input_alt": "#f7f0e6",
            "text": "#202631", "muted": "#667085", "title": "#111827", "border": "#d9cdbb",
            "border_strong": "#b8a791", "primary": "#176b61", "primary_hover": "#11554d",
            "primary_soft": "#d9efeb", "accent": "#b7791f", "accent_soft": "#f4e3c0",
            "success": "#0f766e", "success_soft": "#d9f3ee", "warning": "#b7791f",
            "warning_soft": "#f8ebcc", "danger": "#b42318", "danger_soft": "#f9ddda",
            "info": "#2563eb", "info_soft": "#dde9ff", "disabled": "#a39a8f",
            "selection": "#a7d9d2", "table_alt": "#fbf4ea", "console": "#1f2933",
            "console_text": "#e7e1d7",
            "surface_raised": "#ffffff", "recommended": "#0f766e", "recommended_soft": "#d9f3ee",
        }
    return {
        "bg": "#080d14", "bg_alt": "#0b1220", "panel": "#101827", "panel_alt": "#131d2e",
        "card": "#141f2f", "card_alt": "#1a2638", "input": "#0a111c", "input_alt": "#111a29",
        "text": "#e7edf5", "muted": "#98a6b8", "title": "#f8fbff", "border": "#263449",
        "border_strong": "#3c4d66", "primary": "#2dd4bf", "primary_hover": "#5eead4",
        "primary_soft": "#123a3b", "accent": "#f6c85f", "accent_soft": "#3f3117",
        "success": "#42d392", "success_soft": "#12372d", "warning": "#f6c85f",
        "warning_soft": "#3f3117", "danger": "#fb7185", "danger_soft": "#461923",
        "info": "#60a5fa", "info_soft": "#122b4f", "disabled": "#607086",
        "selection": "#155e63", "table_alt": "#101927", "console": "#070b11",
        "console_text": "#d8e2ef",
        "surface_raised": "#182538", "recommended": "#5eead4", "recommended_soft": "#123a3b",
    }
