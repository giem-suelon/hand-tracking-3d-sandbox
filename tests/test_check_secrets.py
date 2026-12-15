from tools.check_secrets import scan_text

# Literals are split so this file does not trip the scanner itself.


def test_detects_common_keys():
    assert scan_text('key = "AKIA' + 'ABCDEFGHIJKLMNOP"')  # AWS
    assert scan_text("ghp_" + "a" * 36)  # GitHub
    assert scan_text("gho_" + "a" * 36)
    assert scan_text("sk-" + "ant-" + "a" * 40)  # Anthropic
    assert scan_text("sk-" + "a" * 40)  # OpenAI-style
    assert scan_text("AIza" + "a" * 35)  # Google
    assert scan_text("-----BEGIN " + "RSA PRIVATE KEY-----")
    assert scan_text('API_KEY = "' + "x" * 20 + '"')  # generic assignment


def test_ignores_normal_code():
    assert scan_text("api_key = os.environ['API_KEY']") == []
    assert scan_text("API_KEY=") == []  # .env.example placeholder
    assert scan_text("x = np.zeros(21)") == []
