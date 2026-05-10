async function analyzeTweet() {
  const tweet = document.getElementById("tweetInput").value.trim();
  const loading = document.getElementById("loading");
  const results = document.getElementById("results");

  if (!tweet) {
    alert("اكتبي تغريدة أولاً");
    return;
  }

  loading.classList.remove("hidden");
  results.classList.add("hidden");

  const response = await fetch("/predict", {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({ text: tweet })
  });

  const data = await response.json();

  document.getElementById("dialectCard").innerHTML =
    `<h3>Dialect</h3><p>${data.dialect.label}</p><small>${(data.dialect.confidence * 100).toFixed(1)}%</small>`;

  document.getElementById("hateCard").innerHTML =
    `<h3>Hate Speech</h3><p>${data.hate.label}</p><small>${(data.hate.confidence * 100).toFixed(1)}%</small>`;

  document.getElementById("topicCard").innerHTML =
    `<h3>Topic</h3><p>${data.topic.label}</p><small>${(data.topic.confidence * 100).toFixed(1)}%</small>`;

  document.getElementById("explanations").innerHTML =
    data.explanation.map(item =>
      `<span class="word">${item.word}</span>`
    ).join(" ");

  loading.classList.add("hidden");
  results.classList.remove("hidden");
}