
"""New holdout examples for binary relevance evaluation."""

def get_holdout_data():
    """Return new manually labeled examples across five topics."""

    return [
        # Solar Energy
        (
            "What factors affect the efficiency of photovoltaic solar cells?",
            "Solar cell efficiency depends on material properties, sunlight absorption, and electrical losses.",
            "relevant",
        ),
        (
            "What factors affect the efficiency of photovoltaic solar cells?",
            "Researchers are developing perovskite solar cells to improve photovoltaic conversion efficiency.",
            "relevant",
        ),
        (
            "What factors affect the efficiency of photovoltaic solar cells?",
            "Wind turbines generate electricity by converting the kinetic energy of moving air.",
            "irrelevant",
        ),
        (
            "What factors affect the efficiency of photovoltaic solar cells?",
            "Solar panel orientation and shading can influence the amount of electricity produced.",
            "relevant",
        ),
        (
            "What factors affect the efficiency of photovoltaic solar cells?",
            "The human digestive system breaks down food and absorbs nutrients.",
            "irrelevant",
        ),

        # Electric Vehicles
        (
            "How does battery management improve electric vehicle performance?",
            "Battery management systems monitor cell voltage and temperature to maintain safe battery operation.",
            "relevant",
        ),
        (
            "How does battery management improve electric vehicle performance?",
            "Fast charging technologies can reduce the time required to recharge electric vehicle batteries.",
            "relevant",
        ),
        (
            "How does battery management improve electric vehicle performance?",
            "Solar farms use photovoltaic modules to generate renewable electricity.",
            "irrelevant",
        ),
        (
            "How does battery management improve electric vehicle performance?",
            "Lithium-ion battery degradation can reduce the driving range of electric vehicles over time.",
            "relevant",
        ),
        (
            "How does battery management improve electric vehicle performance?",
            "Ancient civilizations developed different systems of agriculture and irrigation.",
            "irrelevant",
        ),

        # Water Pollution
        (
            "How do microplastics affect freshwater ecosystems?",
            "Microplastics can enter rivers and lakes and may be ingested by aquatic organisms.",
            "relevant",
        ),
        (
            "How do microplastics affect freshwater ecosystems?",
            "Wastewater treatment technologies can help remove pollutants before water is released into rivers.",
            "relevant",
        ),
        (
            "How do microplastics affect freshwater ecosystems?",
            "Electric motors convert electrical energy into mechanical motion.",
            "irrelevant",
        ),
        (
            "How do microplastics affect freshwater ecosystems?",
            "Plastic pollution in aquatic environments can threaten fish and other freshwater species.",
            "relevant",
        ),
        (
            "How do microplastics affect freshwater ecosystems?",
            "Cybersecurity policies help organizations protect confidential digital information.",
            "irrelevant",
        ),

        # AI in Education
        (
            "How can machine learning support early identification of students at academic risk?",
            "Predictive models can analyze student performance data to identify learners who may need additional support.",
            "relevant",
        ),
        (
            "How can machine learning support early identification of students at academic risk?",
            "Learning analytics can help educators monitor student progress and provide targeted interventions.",
            "relevant",
        ),
        (
            "How can machine learning support early identification of students at academic risk?",
            "Computer vision systems can detect objects in images and videos.",
            "irrelevant",
        ),
        (
            "How can machine learning support early identification of students at academic risk?",
            "Educational data mining examines patterns in student data to understand learning outcomes.",
            "relevant",
        ),
        (
            "How can machine learning support early identification of students at academic risk?",
            "Solar thermal systems use sunlight to produce heat for residential and industrial applications.",
            "irrelevant",
        ),

        # Cybersecurity
        (
            "How can organizations detect phishing attacks?",
            "Email security systems can identify suspicious links and messages associated with phishing attempts.",
            "relevant",
        ),
        (
            "How can organizations detect phishing attacks?",
            "Multi-factor authentication adds another verification step to protect user accounts.",
            "relevant",
        ),
        (
            "How can organizations detect phishing attacks?",
            "Photovoltaic technology converts solar radiation into electrical energy.",
            "irrelevant",
        ),
        (
            "How can organizations detect phishing attacks?",
            "Security awareness training teaches employees to recognize suspicious emails and social engineering techniques.",
            "relevant",
        ),
        (
            "How can organizations detect phishing attacks?",
            "Water treatment plants remove contaminants from drinking water.",
            "irrelevant",
        ),
    ]
