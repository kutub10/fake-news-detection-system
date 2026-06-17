const analyzeBtn = document.getElementById("analyzeBtn");

analyzeBtn.addEventListener("click", async () => {

    const newsText =
        document.getElementById("newsInput").value;

    const resultDiv =
        document.getElementById("result");

    const scoresDiv =
        document.getElementById("scores");

    if (newsText.trim() === "") {

        alert("Please enter news text");

        return;
    }

    resultDiv.innerHTML =
        "<h3>Analyzing...</h3>";

    scoresDiv.innerHTML = "";

    try {

        const response = await fetch(
            "/predict",
            {
                method: "POST",

                headers: {
                    "Content-Type":
                        "application/json"
                },

                body: JSON.stringify({
                    news: newsText
                })
            }
        );

        const data =
            await response.json();

        if (data.error) {

            resultDiv.innerHTML =
                `<p>${data.error}</p>`;

            return;
        }

        let resultClass =
            data.prediction === "FAKE NEWS"
            ? "fake"
            : "real";

        resultDiv.innerHTML = `
            <div class="result-card ${resultClass}">
                ${data.prediction}
            </div>
        `;

        let scoresHTML = `
            <h2>Model Confidence Scores</h2>
        `;

        for (let model in data.scores) {

            let score =
                data.scores[model];

            let percentage =
                Math.round(score * 100);

            scoresHTML += `
                <div class="score-box">

                    <div class="score-title">
                        ${model}
                    </div>

                    <div class="progress">

                        <div
                            class="progress-bar"
                            style="
                                width:${percentage}%;
                                background:#007bff;
                            "
                        >
                            ${percentage}%
                        </div>

                    </div>

                </div>
            `;
        }

        scoresDiv.innerHTML =
            scoresHTML;

    }

    catch (error) {

        resultDiv.innerHTML =
            `
            <p>
                Server Error:
                ${error}
            </p>
            `;
    }

});
