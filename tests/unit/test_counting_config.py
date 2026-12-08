from configs.counting import CountingConfig


def test_default_config():
    config = CountingConfig()
    assert (config.line_y, config.trigger_buffer, config.belt_divider) == (550, 40, 540)


def test_custom_config():
    config = CountingConfig(line_y=300, trigger_buffer=60, belt_divider=400)
    assert (config.line_y, config.trigger_buffer, config.belt_divider) == (300, 60, 400)
