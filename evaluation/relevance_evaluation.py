
"""Evaluation dataset for semantic relevance classification."""

def get_evaluation_data():
    """Return manually labeled relevance examples across five topics."""

    evaluation_data = [
        # Solar Energy
        (
            "How do solar panels generate renewable electricity?",
            "Photovoltaic solar panels convert sunlight directly into electrical energy.",
            "highly_relevant",
        ),
        (
            "How do solar panels generate renewable electricity?",
            "Solar farms produce electricity and reduce dependence on fossil fuels.",
            "highly_relevant",
        ),
        (
            "How do solar panels generate renewable electricity?",
            "Renewable energy systems include solar power and wind power.",
            "relevant",
        ),
        (
            "How do solar panels generate renewable electricity?",
            "Electricity consumption is increasing in modern cities.",
            "partially_relevant",
        ),
        (
            "How do solar panels generate renewable electricity?",
            "Ancient Roman architecture used columns and stone buildings.",
            "irrelevant",
        ),

        # Electric Vehicles
        (
            "How do electric vehicles use batteries and charging stations?",
            "Electric vehicles use rechargeable lithium-ion batteries to power electric motors.",
            "highly_relevant",
        ),
        (
            "How do electric vehicles use batteries and charging stations?",
            "EV charging stations provide electricity to rechargeable vehicle batteries.",
            "highly_relevant",
        ),
        (
            "How do electric vehicles use batteries and charging stations?",
            "Sustainable transportation includes electric cars and public transport.",
            "relevant",
        ),
        (
            "How do electric vehicles use batteries and charging stations?",
            "Air pollution is a major problem in large urban areas.",
            "partially_relevant",
        ),
        (
            "How do electric vehicles use batteries and charging stations?",
            "Ancient Greek literature contains many historical poems.",
            "irrelevant",
        ),

        # Water Pollution
        (
            "What causes water pollution and how can wastewater be treated?",
            "Industrial wastewater releases harmful chemicals into rivers and lakes.",
            "highly_relevant",
        ),
        (
            "What causes water pollution and how can wastewater be treated?",
            "Water treatment processes remove contaminants from polluted water.",
            "highly_relevant",
        ),
        (
            "What causes water pollution and how can wastewater be treated?",
            "Plastic waste and poor waste management contribute to environmental pollution.",
            "relevant",
        ),
        (
            "What causes water pollution and how can wastewater be treated?",
            "Climate change affects ecosystems and environmental conditions.",
            "partially_relevant",
        ),
        (
            "What causes water pollution and how can wastewater be treated?",
            "Electric vehicle batteries store electrical energy.",
            "irrelevant",
        ),

        # AI in Education
        (
            "How is artificial intelligence used to personalize student learning?",
            "AI-based intelligent tutoring systems adapt educational content to individual student needs.",
            "highly_relevant",
        ),
        (
            "How is artificial intelligence used to personalize student learning?",
            "Machine learning models analyze student performance to recommend personalized learning materials.",
            "highly_relevant",
        ),
        (
            "How is artificial intelligence used to personalize student learning?",
            "Educational technology includes digital learning platforms and online courses.",
            "relevant",
        ),
        (
            "How is artificial intelligence used to personalize student learning?",
            "Students use computers and the internet for different academic activities.",
            "partially_relevant",
        ),
        (
            "How is artificial intelligence used to personalize student learning?",
            "Solar panels convert sunlight into electricity.",
            "irrelevant",
        ),

        # Cybersecurity
        (
            "How can cybersecurity protect computer networks from cyber attacks?",
            "Firewalls and intrusion detection systems protect computer networks from malicious attacks.",
            "highly_relevant",
        ),
        (
            "How can cybersecurity protect computer networks from cyber attacks?",
            "Encryption protects sensitive data from unauthorized access.",
            "highly_relevant",
        ),
        (
            "How can cybersecurity protect computer networks from cyber attacks?",
            "Information security includes data protection and privacy management.",
            "relevant",
        ),
        (
            "How can cybersecurity protect computer networks from cyber attacks?",
            "Cloud computing provides remote access to digital services.",
            "partially_relevant",
        ),
        (
            "How can cybersecurity protect computer networks from cyber attacks?",
            "Photovoltaic cells convert sunlight into electrical energy.",
            "irrelevant",
        ),
    ]

    return evaluation_data
