# Image Alt Text Generator with LangGraph

An intelligent system for generating accessible alt text labels for images using LLM and LangGraph. The system classifies image complexity and generates appropriate alt text descriptions following EAA (European Accessibility Act) guidelines.

## Overview

This project implements a sophisticated multi-agent workflow that:
1. Analyzes image complexity (Simple, Moderate, Complex)
2. Validates classifications through feedback loops
3. Generates contextually appropriate alt text labels
4. Optimizes output through iterative refinement

## Features

- **Intelligent Complexity Classification**: Automatically categorizes images into Simple, Moderate, or Complex based on visual content and text density
- **Self-Correcting Workflow**: Implements feedback loops for both complexity analysis and alt text generation
- **STEM-Focused**: Optimized for scientific, technical, medical, and academic imagery
- **Accessibility-First**: Generates alt text following EAA guidelines with appropriate length constraints
- **Multi-Label Generation**: Creates 5 distinct alt text options per image for flexibility
- **State Management**: Uses LangGraph for robust workflow orchestration and state tracking

## Architecture

The system uses a directed graph workflow with the following nodes:

```
START → load_image → image_complexity_analyzer → image_complexity_optimizer
                                                        ↓ (if validated)
                                                    prompt_selector
                                                        ↓
                                                alter_text_generator → alter_text_optimizer → END
                                                        ↑                                       ↓
                                                        └───────── (if retry needed) ──────────┘
```

## Prerequisites

- Python 3.8+
- Azure OpenAI API access

## Installation

1. Clone the repository:
```bash
git clone https://github.com/s-priyan/Image-Alt-Text-Generator.git
cd Image-Alt-Text-Generator
```

2. Install required packages:
```bash
uv init
uv run alter_text_generator.py
```

3. Set up environment variables:
Create a `.env` file in the project root

### Example Output
![Graph Structure](statics/state_graph.png)
```python
# For a complex flowchart
[
    SingleImageDescription(alt_text_label="Flowchart showing a multi-step process with decision points, start and end nodes, and labeled arrows indicating workflow progression through various stages including data input, validation, processing, and output generation."),
    SingleImageDescription(alt_text_label="Process diagram illustrating a branching workflow with rectangular process boxes, diamond-shaped decision nodes, and directional arrows, depicting a complete cycle from initialization through conditional logic to final output."),
    # ... 3 more variations
]

## How It Works

### 1. Image Loading
The system reads the image file and converts it to base64 encoding for processing by the vision model.

### 2. Complexity Analysis
A specialized prompt analyzes the image against defined criteria to classify it into one of three complexity levels.

### 3. Complexity Validation
A judge agent reviews the classification and provides feedback. If the classification is incorrect, the system retries the analysis.

### 4. Prompt Selection
Based on validated complexity, the system selects an appropriate prompt template with specific character length constraints.

### 5. Alt Text Generation
The vision model generates 5 distinct alt text labels following the selected prompt guidelines.

### 6. Alt Text Optimization
Another judge agent validates the generated alt text. If improvements are needed, the system regenerates the labels with feedback.

### 7. Output
Final validated alt text labels are returned for use.

## Key Components

### Models
- `ComplexityClassifier`: Pydantic model for complexity classification
- `ImageInformation`: Container for multiple alt text labels
- `SingleImageDescription`: Individual alt text label
- `FeedBackImageComplexity`: Feedback model for complexity validation
- `FeedBackAltText`: Feedback model for alt text validation

### Core Functions
- `load_image()`: Encodes image to base64
- `image_complexity_analyzer()`: Classifies image complexity
- `image_complexity_optimizer()`: Validates complexity classification
- `prompt_selector()`: Chooses appropriate prompt based on complexity
- `alter_text_generator()`: Creates alt text labels
- `alter_text_optimizer()`: Validates and provides feedback on alt text

### Conditional Logic
- `image_complexity_retry_condition()`: Determines if complexity needs re-analysis
- `alter_text_retry_condition()`: Determines if alt text needs regeneration

## Configuration

### Adjusting Character Limits
Modify the character ranges in `prompt_selector()`:

```python
# Simple images
"Ensure the output alt text is **between 40 and 50 characters** in length."

# Moderate images
"Ensure the output alt text is **between 150 and 180 characters** in length."

# Complex images
"Ensure the output alt text is **between 300 and 400 characters** in length."
```

### Changing Number of Labels
Update the prompt in `alter_text_generator()`:

```python
"generate 5 distinct **alt text labels**"  # Change 5 to desired number
```

## Best Practices

1. **Provide Context**: Use `cross_referenced_description` to provide additional context about where the image appears
2. **Image Quality**: Ensure images are clear and readable for better analysis
3. **Supported Formats**: PNG, JPG, JPEG, GIF, WebP
4. **File Size**: Keep images under 20MB for optimal processing

## Limitations

- Requires active Azure OpenAI API connection
- Processing time increases with retry loops
- Limited to image formats supported by GPT vision
- Alt text quality depends on image clarity and context

## Future Enhancements

- [ ] Add support for multiple languages
- [ ] Implement confidence scoring for generated alt text
- [ ] Add batch processing capabilities
- [ ] Create web interface for easier usage
- [ ] Support for video frame extraction and alt text
- [ ] Custom complexity criteria configuration
- [ ] Performance metrics and analytics dashboard

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request


## Acknowledgments

- Built with [LangChain](https://www.langchain.com/) and [LangGraph](https://langchain-ai.github.io/langgraph/)
- Powered by Azure OpenAI
- Follows EAA (European Accessibility Act) guidelines

## Support

For issues, questions, or contributions, please open an issue in the repository.

---

**Note**: This system is designed to assist in creating accessible content but should be reviewed by accessibility experts for production use.