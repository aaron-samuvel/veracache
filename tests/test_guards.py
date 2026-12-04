from veracache.guards import antonym_mismatch, cacheable, check_hit, entities, numbers, order_mismatch


def test_numbers_extraction():
    assert numbers("Convert 5 km to miles") == {"5"}
    assert numbers("What is 15% of 1,200?") == {"15%", "1200"}


def test_number_mismatch_vetoes():
    assert check_hit("Convert 5 km to miles", "Convert 50 km to miles").reason == "number_mismatch"
    assert check_hit("How many miles is 5 km?", "5 kilometers in miles").ok


def test_entity_substitution_vetoes_but_recasing_does_not():
    assert check_hit("What is the capital of France?", "What is the capital of Germany?").reason == "entity_mismatch"
    assert check_hit("How do I reverse a string in Python?", "python reverse string").ok
    assert "python" in entities("How do I use Python?")


def test_negation_mismatch():
    assert check_hit("Is it safe to eat raw eggs?", "Is it not safe to eat raw eggs?").reason == "negation_mismatch"


def test_directional_guards():
    assert antonym_mismatch("sort ascending", "sort descending")
    assert antonym_mismatch("from smallest to largest", "from largest to smallest")
    assert not antonym_mismatch("sort ascending", "ascending sort")
    assert order_mismatch("Convert 100 Fahrenheit to Celsius", "Convert 100 Celsius to Fahrenheit")
    assert not order_mismatch("Fahrenheit to Celsius", "Fahrenheit to Celsius please")
    assert check_hit("sort ascending", "sort descending", directional=False).ok
    assert not check_hit("sort ascending", "sort descending").ok


def test_time_sensitive_not_cacheable():
    assert not cacheable("What is the weather today in Mumbai?").ok
    assert not cacheable("latest news on AI").ok
    assert cacheable("What is photosynthesis?").ok
