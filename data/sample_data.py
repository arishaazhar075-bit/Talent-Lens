SAMPLE_JD = """Position: AI Engineer Intern
Eligibility: Final year students (graduating in 2026) or fresh graduates (graduated in 2025 or 2026 only)

We are looking for a motivated AI Engineer Intern to join our team. The ideal candidate should have a strong foundation in Python programming and machine learning fundamentals. Experience with data preprocessing using pandas and numpy is required. Familiarity with deep learning frameworks such as TensorFlow or PyTorch is highly desirable. Knowledge of NLP (Natural Language Processing) or computer vision concepts is a plus. Candidates should understand basic algorithms and data structures, have exposure to Git version control, and be comfortable working with REST APIs. Experience with cloud platforms (AWS/GCP) and basic SQL knowledge will be considered an advantage. Strong problem-solving skills and willingness to learn new technologies are essential.

Requirements:
- Currently in final year (graduating 2026) OR graduated in 2025/2026
- Strong Python programming skills
- Understanding of machine learning fundamentals
- Familiarity with pandas, numpy for data handling
- Basic knowledge of TensorFlow/PyTorch (preferred, not mandatory)
- Understanding of NLP or computer vision basics (a plus)
- Familiarity with Git, REST APIs
- Good communication and problem-solving skills"""


SAMPLE_QA = [
    {
        "question": "Tell me about your experience with Python and machine learning.",
        "answer": "I have around 1.5 years of experience with Python, mainly for data analysis and machine learning projects during my final year. I used pandas and numpy for data preprocessing, and built a few classification models using scikit-learn. I also completed a course project involving TensorFlow for image classification."
    },
    {
        "question": "How would you handle missing or messy data before training a model?",
        "answer": "I would first explore the dataset using pandas to check for missing values and outliers. Depending on the situation, I'd either drop rows with too many missing values, or fill them using mean/median imputation. I'd also normalize numerical features using numpy before feeding them into the model."
    },
    {
        "question": "Have you worked with any deep learning frameworks like TensorFlow or PyTorch?",
        "answer": "Yes, I used TensorFlow in my final year project to build a CNN model for image classification. I also experimented with PyTorch briefly in a computer vision assignment, but I'm more comfortable with TensorFlow currently."
    },
    {
        "question": "Do you have any exposure to NLP or computer vision concepts?",
        "answer": "I worked on a sentiment analysis project using NLP techniques like tokenization and TF-IDF, and also built a basic image classifier for a computer vision course. I understand concepts like CNNs for vision and embeddings for NLP at a basic level."
    },
    {
        "question": "How comfortable are you with Git, REST APIs, and cloud platforms?",
        "answer": "I use Git regularly for version control in my projects, including branching and pull requests. I've built and consumed REST APIs in a couple of Flask projects. I have basic exposure to AWS, mainly for storing datasets in S3, but I haven't used it extensively for deployment yet."
    },
]