from app.autofetch import _canonical_license, _minimum_clip_count


def test_autofetch_minimum_clip_count_is_configured_for_one_clip():
    assert _minimum_clip_count() == 1


def test_autofetch_accepts_only_open_allowed_license_families():
    assert _canonical_license(
        "CC BY 4.0",
        "https://creativecommons.org/licenses/by/4.0/",
    ) == ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
    assert _canonical_license(
        "CC BY-SA 3.0",
        "https://creativecommons.org/licenses/by-sa/3.0/",
    ) == ("CC BY-SA 3.0", "https://creativecommons.org/licenses/by-sa/3.0/")
    assert _canonical_license("Public Domain", "") == (
        "Public Domain",
        "https://creativecommons.org/publicdomain/mark/1.0/",
    )
    assert _canonical_license("CC BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/") is None
    assert _canonical_license("CC BY-ND 4.0", "https://creativecommons.org/licenses/by-nd/4.0/") is None
    assert _canonical_license("", "") is None

