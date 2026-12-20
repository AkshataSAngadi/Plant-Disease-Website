const input = document.getElementById("leafImage");
const preview = document.getElementById("preview");
const form = document.getElementById("uploadForm");
const result = document.getElementById("result");

input.addEventListener("change", () => {
    const file = input.files[0];

    if (file) {
        preview.src = URL.createObjectURL(file);
        preview.style.display = "block";
        result.textContent = "";
    }
});

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    if (!input.files.length) {
        result.textContent = "Please select a leaf image.";
        return;
    }

    result.textContent = "Uploading image...";

    const data = new FormData();
    data.append("image", input.files[0]);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: data
        });

        const output = await response.json();
        result.textContent = output.message || output.error;
    } catch {
        result.textContent = "Unable to connect to the server.";
    }
});