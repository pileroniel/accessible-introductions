// My page logic: send the chosen photo to the server, then show and speak the description.
//
// 1. When a photo is taken or chosen, I show a preview and upload it to /api/describe straight away
// 2. I put the summary in the status area, which screen readers announce on their own
// 3. If "Read the description aloud" is on, I also speak it with the browser's speech API
// 4. I list each person's details (certainty and top guesses) in a collapsible section
//
// Speech API: https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis

const $ = (id) => document.getElementById(id);
const statusEl = $("status");
const speakBox = $("speak");
let lastSummary = "";

// I remember the read-aloud choice on this device
speakBox.checked = localStorage.getItem("speak") !== "off";
speakBox.addEventListener("change", () => {
  localStorage.setItem("speak", speakBox.checked ? "on" : "off");
  if (!speakBox.checked) speechSynthesis.cancel();
});

function speak(text) {
  if (!speakBox.checked || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel(); // stop anything still being read before starting the new one
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

// iPhones only allow speech that starts from a tap, and my result arrives later from the server.
// So I speak an empty sentence during the tap, which unlocks speech for the rest of the visit.
let speechUnlocked = false;
function unlockSpeech() {
  if (speechUnlocked || !("speechSynthesis" in window)) return;
  speechSynthesis.speak(new SpeechSynthesisUtterance(""));
  speechUnlocked = true;
}
document.querySelectorAll("label.button, button").forEach((el) => el.addEventListener("click", unlockSpeech));

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", isError);
}

const LEVEL_WORDS = {
  specific: "confident",
  group: "unsure of the exact type, so I named the general kind",
  either: "unsure between two",
  unknown: "not confident enough to say",
};

function showPeople(people) {
  const list = $("people");
  list.replaceChildren();
  for (const p of people) {
    const li = document.createElement("li");
    li.textContent = p.description;
    const extra = document.createElement("span");
    const guesses = p.garment.top3
      .map((g) => `${g.class.replaceAll("_", " ")} ${Math.round(g.probability * 100)}%`)
      .join(", ");
    extra.textContent = `Certainty: ${LEVEL_WORDS[p.garment.level]}. Top guesses: ${guesses}.`;
    li.append(extra);
    list.append(li);
  }
  $("details").hidden = people.length === 0;
}

async function describe(file) {
  if (!file) return;
  // 1. preview
  const preview = $("preview");
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(file);
  $("preview-wrap").hidden = false;
  $("details").hidden = true;
  $("result-actions").hidden = true;
  setStatus("Describing the photo, please wait…");

  // 2. upload
  const form = new FormData();
  form.append("photo", file);
  try {
    const res = await fetch("/api/describe", { method: "POST", body: form });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `The server said ${res.status}.`);

    // 3. show and speak
    lastSummary = body.summary;
    setStatus(lastSummary);
    speak(lastSummary);
    showPeople(body.people);
    $("result-actions").hidden = false;
  } catch (err) {
    const msg = err instanceof TypeError
      ? "I couldn't reach the server. Check that it's running and that you're on the same Wi-Fi."
      : err.message;
    setStatus(msg, true);
    speak(msg);
  }
}

for (const id of ["camera", "gallery"]) {
  const input = $(id);
  input.addEventListener("change", () => {
    describe(input.files[0]);
    input.value = ""; // so choosing the same photo again still triggers a new description
  });
}

$("repeat").addEventListener("click", () => {
  // "Read again" always speaks, even with the checkbox off, because the user asked for it
  if (!lastSummary || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(lastSummary));
});
$("stop").addEventListener("click", () => speechSynthesis.cancel());
