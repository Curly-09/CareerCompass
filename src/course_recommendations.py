"""
Career Compass - Course recommendation mapping.

Maps each of the 12 predicted job roles to a curated list of real, well-known
courses (with providers). This is the "parse the predicted career -> return
recommended courses" step from the project workflow diagram.
"""

COURSE_MAP = {
    "Applications Developer": [
        "CS50's Introduction to Programming with Python (HarvardX / edX)",
        "Java Programming and Software Engineering Fundamentals (Duke, Coursera)",
        ".NET / C# Fundamentals (Microsoft Learn)",
        "Design Patterns (University of Alberta, Coursera)",
    ],
    "CRM Technical Developer": [
        "Salesforce Platform Developer I (Trailhead / Salesforce)",
        "Microsoft Dynamics 365 Fundamentals (Microsoft Learn)",
        "Salesforce Administrator Certification Prep (Coursera)",
        "APIs & Integrations for CRM (Postman / Salesforce)",
    ],
    "Database Developer": [
        "Databases: Relational Databases and SQL (Stanford Online)",
        "SQL for Data Science (UC Davis, Coursera)",
        "Oracle Database SQL Certified Associate",
        "MongoDB for Developers (MongoDB University)",
    ],
    "Mobile Applications Developer": [
        "Android Development with Kotlin (Google, Udacity)",
        "iOS App Development with Swift (Apple / Coursera)",
        "Meta React Native Specialization (Coursera)",
        "Flutter & Dart - The Complete Guide (Udemy)",
    ],
    "Network Security Engineer": [
        "CompTIA Security+ (SY0-701)",
        "Cisco CCNA Security",
        "Google Cybersecurity Professional Certificate (Coursera)",
        "Certified Ethical Hacker (CEH, EC-Council)",
    ],
    "Software Developer": [
        "The Odin Project (Full curriculum)",
        "Data Structures and Algorithms Specialization (UC San Diego, Coursera)",
        "Git & GitHub (Google / Coursera)",
        "Clean Code & Refactoring (Udemy)",
    ],
    "Software Engineer": [
        "MIT 6.100L Introduction to CS and Programming (OpenCourseWare)",
        "Software Engineering: Introduction (UBC, edX)",
        "System Design (Grokking the System Design Interview)",
        "Agile Software Development (Coursera)",
    ],
    "Software Quality Assurance (QA) / Testing": [
        "ISTQB Certified Tester Foundation Level",
        "Selenium WebDriver with Java (Udemy)",
        "Software Testing and Automation Specialization (Minnesota, Coursera)",
        "API Testing with Postman",
    ],
    "Systems Security Administrator": [
        "CompTIA Server+ / Linux+",
        "Red Hat Certified System Administrator (RHCSA)",
        "Google Cloud / AWS Security Fundamentals",
        "Windows Server Administration (Microsoft Learn)",
    ],
    "Technical Support": [
        "Google IT Support Professional Certificate (Coursera)",
        "CompTIA A+",
        "ITIL 4 Foundation",
        "Networking Basics (Cisco Networking Academy)",
    ],
    "UX Designer": [
        "Google UX Design Professional Certificate (Coursera)",
        "Interaction Design Specialization (UC San Diego, Coursera)",
        "Figma UI/UX Design Essentials (Udemy)",
        "Foundations of UX by Interaction Design Foundation",
    ],
    "Web Developer": [
        "The Web Developer Bootcamp (Udemy)",
        "Meta Front-End Developer Professional Certificate (Coursera)",
        "Full Stack Open (University of Helsinki)",
        "freeCodeCamp Responsive Web Design",
    ],
}


def recommend_courses(role: str):
    """Return the recommended course list for a predicted role."""
    return COURSE_MAP.get(role, [
        "Explore foundational CS courses on Coursera / edX",
        "Build a portfolio project in your area of interest",
    ])
