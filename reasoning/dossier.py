"""Alert evidence dossier builder."""


def build_dossier(
    alert_type: str,
    zone: str,
    evidence_frame_ids: list[str],
    justification: str,
) -> dict:
    """Build the evidence payload attached to an alert."""
    return {
        "alert_type": alert_type,
        "zone": zone,
        "evidence_frame_ids": evidence_frame_ids,
        "justification": justification,
    }
