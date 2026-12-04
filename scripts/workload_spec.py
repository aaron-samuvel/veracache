"""Hand-written LLM-style query workload for VeraCache evaluation.

Each *family* holds two intents that are lexically close but need DIFFERENT
answers (a "near-miss" pair, e.g. km->miles for 5 vs 50, Python vs Java).
Every intent has several paraphrases that need the SAME answer.
Categories let us test per-category thresholds.

Ground truth: two prompts may share a cached answer iff they have the same intent id.
"""

FAMILIES = [
    # ---------------- programming ----------------
    (
        "programming",
        [
            "How do I reverse a string in Python?",
            "What's the easiest way to reverse a string using Python?",
            "Python: how can I reverse a str?",
            "Reverse a string in Python - how?",
        ],
        [
            "How do I reverse a string in Java?",
            "What's the easiest way to reverse a string using Java?",
            "Java: how can I reverse a String?",
            "Reverse a string in Java - how?",
        ],
    ),
    (
        "programming",
        [
            "How do I sort a list in ascending order in Python?",
            "Python sort list ascending",
            "What is the way to sort a Python list from smallest to largest?",
        ],
        [
            "How do I sort a list in descending order in Python?",
            "Python sort list descending",
            "What is the way to sort a Python list from largest to smallest?",
        ],
    ),
    (
        "programming",
        [
            "What is the difference between a list and a tuple in Python?",
            "Explain list vs tuple in Python",
            "How are Python lists different from tuples?",
        ],
        [
            "What is the difference between a list and a set in Python?",
            "Explain list vs set in Python",
            "How are Python lists different from sets?",
        ],
    ),
    (
        "programming",
        [
            "How do I read a CSV file with pandas?",
            "Load a CSV into a pandas DataFrame",
            "What's the pandas function to open a csv file?",
            "How to import CSV data using pandas?",
        ],
        [
            "How do I write a DataFrame to a CSV file with pandas?",
            "Save a pandas DataFrame as CSV",
            "What's the pandas function to export a DataFrame to csv?",
        ],
    ),
    (
        "programming",
        [
            "How do I create a virtual environment in Python?",
            "How to make a Python venv?",
            "Steps to set up a Python virtual environment",
            "Create venv python",
        ],
        [
            "How do I delete a virtual environment in Python?",
            "How to remove a Python venv?",
            "Steps to get rid of a Python virtual environment",
        ],
    ),
    (
        "programming",
        ["What does HTTP status code 404 mean?", "Meaning of HTTP 404", "What is a 404 error?"],
        ["What does HTTP status code 500 mean?", "Meaning of HTTP 500", "What is a 500 error?"],
    ),
    (
        "programming",
        [
            "How do I undo the last git commit but keep my changes?",
            "Git: revert last commit and keep the changes in my working tree",
            "How can I uncommit the most recent commit without losing changes?",
        ],
        [
            "How do I undo the last git commit and discard my changes?",
            "Git: remove last commit and throw away the changes",
            "How can I delete the most recent commit including its changes?",
        ],
    ),
    (
        "programming",
        [
            "How do I center a div horizontally with CSS?",
            "CSS center a div horizontally",
            "What's the best way to horizontally center a div in CSS?",
        ],
        [
            "How do I center a div vertically with CSS?",
            "CSS center a div vertically",
            "What's the best way to vertically center a div in CSS?",
        ],
    ),
    (
        "programming",
        ["What is a primary key in SQL?", "Explain primary key in a SQL database", "Define primary key (SQL)"],
        ["What is a foreign key in SQL?", "Explain foreign key in a SQL database", "Define foreign key (SQL)"],
    ),
    (
        "programming",
        [
            "How do I install Docker on Ubuntu?",
            "Install Docker Ubuntu steps",
            "What are the steps to set up Docker on an Ubuntu machine?",
        ],
        [
            "How do I install Docker on Windows?",
            "Install Docker Windows steps",
            "What are the steps to set up Docker on a Windows machine?",
        ],
    ),
    (
        "programming",
        [
            "What is the time complexity of binary search?",
            "Big-O of binary search",
            "How fast is binary search in terms of time complexity?",
        ],
        [
            "What is the time complexity of linear search?",
            "Big-O of linear search",
            "How fast is linear search in terms of time complexity?",
        ],
    ),
    (
        "programming",
        [
            "Write a Python function to check if a number is prime",
            "Python code to test whether a number is prime",
            "Give me a prime number checker in Python",
        ],
        [
            "Write a Python function to check if a number is even",
            "Python code to test whether a number is even",
            "Give me an even number checker in Python",
        ],
    ),
    # ---------------- general knowledge ----------------
    (
        "knowledge",
        [
            "What is the capital of France?",
            "Which city is the capital of France?",
            "France's capital city is?",
            "Tell me the capital of France",
        ],
        [
            "What is the capital of Germany?",
            "Which city is the capital of Germany?",
            "Germany's capital city is?",
            "Tell me the capital of Germany",
        ],
    ),
    (
        "knowledge",
        ["Who wrote Romeo and Juliet?", "Author of Romeo and Juliet?", "Which writer is Romeo and Juliet by?"],
        ["Who wrote Pride and Prejudice?", "Author of Pride and Prejudice?", "Which writer is Pride and Prejudice by?"],
    ),
    (
        "knowledge",
        [
            "What is photosynthesis?",
            "Explain photosynthesis in simple terms",
            "How does photosynthesis work?",
            "Define photosynthesis",
        ],
        [
            "What is cellular respiration?",
            "Explain cellular respiration in simple terms",
            "How does cellular respiration work?",
            "Define cellular respiration",
        ],
    ),
    (
        "knowledge",
        [
            "How far is the Moon from the Earth?",
            "Distance between Earth and the Moon",
            "What is the distance from Earth to the Moon?",
        ],
        [
            "How far is the Sun from the Earth?",
            "Distance between Earth and the Sun",
            "What is the distance from Earth to the Sun?",
        ],
    ),
    (
        "knowledge",
        [
            "What is the boiling point of water in Celsius?",
            "At what temperature does water boil in Celsius?",
            "Water boiling point °C",
        ],
        [
            "What is the freezing point of water in Celsius?",
            "At what temperature does water freeze in Celsius?",
            "Water freezing point °C",
        ],
    ),
    (
        "knowledge",
        [
            "Who was the first person to walk on the Moon?",
            "First man on the Moon?",
            "Who first stepped onto the lunar surface?",
        ],
        ["Who was the first person to go into space?", "First man in space?", "Who first travelled to outer space?"],
    ),
    (
        "knowledge",
        [
            "What is the largest planet in our solar system?",
            "Biggest planet in the solar system?",
            "Which planet is the largest in our solar system?",
        ],
        [
            "What is the smallest planet in our solar system?",
            "Smallest planet in the solar system?",
            "Which planet is the smallest in our solar system?",
        ],
    ),
    (
        "knowledge",
        ["What causes the seasons on Earth?", "Why does Earth have seasons?", "Explain the reason for the seasons"],
        ["What causes the tides on Earth?", "Why does Earth have tides?", "Explain the reason for ocean tides"],
    ),
    # ---------------- maths / conversions (number-sensitive) ----------------
    (
        "math",
        ["Convert 5 km to miles", "How many miles is 5 km?", "5 kilometers in miles"],
        ["Convert 50 km to miles", "How many miles is 50 km?", "50 kilometers in miles"],
    ),
    (
        "math",
        ["What is 15% of 200?", "Calculate 15 percent of 200", "15% of 200 equals?"],
        ["What is 25% of 200?", "Calculate 25 percent of 200", "25% of 200 equals?"],
    ),
    (
        "math",
        ["What is the square root of 144?", "Square root of 144?", "sqrt(144) = ?"],
        ["What is the square root of 169?", "Square root of 169?", "sqrt(169) = ?"],
    ),
    (
        "math",
        ["Convert 100 Fahrenheit to Celsius", "100 F in C", "What is 100 degrees Fahrenheit in Celsius?"],
        ["Convert 100 Celsius to Fahrenheit", "100 C in F", "What is 100 degrees Celsius in Fahrenheit?"],
    ),
    (
        "math",
        ["How many seconds are in an hour?", "Number of seconds in one hour", "Seconds per hour?"],
        ["How many seconds are in a day?", "Number of seconds in one day", "Seconds per day?"],
    ),
    (
        "math",
        [
            "What is the area of a circle with radius 3?",
            "Area of circle radius 3",
            "Compute the area of a circle whose radius is 3",
        ],
        [
            "What is the area of a circle with radius 7?",
            "Area of circle radius 7",
            "Compute the area of a circle whose radius is 7",
        ],
    ),
    # ---------------- how-to / everyday ----------------
    (
        "howto",
        [
            "How do I boil an egg?",
            "What's the best way to boil eggs?",
            "Steps to boil an egg",
            "How long should I boil an egg and how?",
        ],
        ["How do I poach an egg?", "What's the best way to poach eggs?", "Steps to poach an egg"],
    ),
    (
        "howto",
        ["How can I improve my sleep quality?", "Tips for better sleep", "How do I sleep better at night?"],
        ["How can I improve my concentration?", "Tips for better focus", "How do I concentrate better while studying?"],
    ),
    (
        "howto",
        ["How do I write a good resume?", "Tips for writing a strong resume", "What makes a resume good?"],
        [
            "How do I write a good cover letter?",
            "Tips for writing a strong cover letter",
            "What makes a cover letter good?",
        ],
    ),
    (
        "howto",
        ["How do I take a screenshot on Windows?", "Windows screenshot shortcut", "Capture the screen on Windows"],
        ["How do I take a screenshot on a Mac?", "Mac screenshot shortcut", "Capture the screen on macOS"],
    ),
    (
        "howto",
        ["Is it safe to eat raw eggs?", "Can you safely eat raw eggs?", "Are raw eggs safe to eat?"],
        ["Is it not safe to eat raw chicken?", "Why can't you eat raw chicken?", "Is raw chicken unsafe to eat?"],
    ),
    (
        "howto",
        ["How do I get rid of a cold quickly?", "Fastest way to recover from a cold", "Remedies to cure a cold fast"],
        [
            "How do I get rid of a headache quickly?",
            "Fastest way to relieve a headache",
            "Remedies to cure a headache fast",
        ],
    ),
    # ---------------- customer support style ----------------
    (
        "support",
        [
            "How do I reset my password?",
            "I forgot my password, how can I reset it?",
            "Steps to change a forgotten password",
            "Password reset help",
        ],
        [
            "How do I change my email address?",
            "I want to update my email, how can I do it?",
            "Steps to change the email on my account",
        ],
    ),
    (
        "support",
        ["How do I cancel my subscription?", "I want to cancel my subscription", "Steps to end my subscription plan"],
        [
            "How do I pause my subscription?",
            "I want to pause my subscription",
            "Steps to temporarily suspend my subscription plan",
        ],
    ),
    (
        "support",
        ["What is your refund policy?", "How do refunds work?", "Can I get a refund, what's the policy?"],
        ["What is your shipping policy?", "How does shipping work?", "What's the policy on delivery and shipping?"],
    ),
    (
        "support",
        ["How do I track my order?", "Where can I see my order status?", "Track my package"],
        ["How do I return my order?", "Where can I start a return?", "Return my package"],
    ),
    (
        "support",
        ["Can I upgrade my plan to Pro?", "How do I upgrade to the Pro plan?", "Upgrade account to Pro"],
        ["Can I downgrade my plan to Basic?", "How do I downgrade to the Basic plan?", "Downgrade account to Basic"],
    ),
]

# Prompts whose answers change over time: must never be served from cache.
TIME_SENSITIVE = [
    "What is the weather today in Mumbai?",
    "What's the latest news on AI?",
    "What is the current price of Bitcoin?",
    "Who won the match yesterday?",
    "What time is it in London right now?",
    "What are the trending topics this week?",
    "What is the USD to INR exchange rate today?",
    "Any breaking news right now?",
]


def intents():
    """Yield (intent_id, category, family_id, [paraphrases])."""
    for fi, (cat, a, b) in enumerate(FAMILIES):
        yield f"f{fi:02d}a", cat, fi, a
        yield f"f{fi:02d}b", cat, fi, b
