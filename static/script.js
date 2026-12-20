
const input = document.getElementById("leafImage");
const preview = document.getElementById("preview");
const form = document.getElementById("uploadForm");
const result = document.getElementById("result");
const analyseButton = form.querySelector('button[type="submit"]');

// Display selected image
input.addEventListener("change", () => {
    const file = input.files[0];

    if (file) {
        preview.src = URL.createObjectURL(file);
        preview.style.display = "block";
        result.replaceChildren();
    }
});

// Create a result section
function addDetail(container, heading, value) {
    const section = document.createElement("div");

    section.style.margin = "15px 0";
    section.style.padding = "15px";
    section.style.background = "#f1f8f2";
    section.style.borderRadius = "8px";
    section.style.textAlign = "left";

    const title = document.createElement("h3");
    title.textContent = heading;
    title.style.color = "#176b3a";

    const description = document.createElement("p");
    description.textContent = value || "Information unavailable.";
    description.style.lineHeight = "1.6";

    section.appendChild(title);
    section.appendChild(description);
    container.appendChild(section);
}

// Submit image for prediction
form.addEventListener("submit", async (event) => {
    event.preventDefault();

    if (!input.files.length) {
        result.textContent = "Please select a leaf image.";
        return;
    }

    const data = new FormData();
    data.append("image", input.files[0]);

    analyseButton.disabled = true;
    analyseButton.textContent = "Analysing...";
    result.textContent = "Analysing leaf image. Please wait...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: data
        });

        const output = await response.json();

        if (!response.ok) {
            throw new Error(output.error || "Image analysis failed.");
        }

        result.replaceChildren();

        const heading = document.createElement("h2");
        heading.textContent = "Disease Analysis Results";
        result.appendChild(heading);

        addDetail(result, "Crop Name", output.crop);
        addDetail(result, "Disease Name", output.prediction);
        addDetail(result, "Confidence", output.confidence + "%");
        addDetail(result, "Symptoms", output.symptoms);
        addDetail(result, "Precautions", output.precautions);
        addDetail(result, "Scientific Treatment", output.treatment);

        const message = document.createElement("p");
        message.textContent = output.message || "Analysis completed.";
        result.appendChild(message);

    } catch (error) {
        console.error("Prediction error:", error);

        result.textContent = "Error: " + error.message;

    } finally {
        analyseButton.disabled = false;
        analyseButton.textContent = "Analyse Leaf";
    }
});
