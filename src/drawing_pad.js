export default function ({ parentElement, data, setStateValue }) {
    const canvas = parentElement.querySelector("canvas");
    const context = canvas.getContext("2d");
    const predict = parentElement.querySelector(".predict");
    const clear = parentElement.querySelector(".clear");
    const status = parentElement.querySelector(".pad-status");
    if (!context) {
        status.textContent = "The drawing pad is unavailable in this browser.";
        return;
    }
    const listeners = new AbortController();
    const options = { signal: listeners.signal };
    let activePointer = null;
    let previousPoint;
    let submitted = typeof data?.png === "string" && data.png.startsWith("data:image/png;base64,");
    let restored;

    context.lineWidth = 20;
    context.lineCap = "round";
    context.lineJoin = "round";
    context.strokeStyle = "#211a38";

    function updateButtons(hasInk) {
        canvas.dataset.hasInk = String(hasInk);
        predict.disabled = !hasInk;
        clear.disabled = !hasInk;
    }

    function point(event) {
        const rect = canvas.getBoundingClientRect();
        return {
            x: (event.clientX - rect.left) * canvas.width / rect.width,
            y: (event.clientY - rect.top) * canvas.height / rect.height,
        };
    }

    function draw(event) {
        if (event.pointerId !== activePointer) return;
        const next = point(event);
        if (next.x === previousPoint.x && next.y === previousPoint.y) return;
        context.beginPath();
        context.moveTo(previousPoint.x, previousPoint.y);
        context.lineTo(next.x, next.y);
        context.stroke();
        previousPoint = next;
        updateButtons(true);
        if (submitted) status.textContent = "Drawing changed. Select Predict digit to update the result.";
    }

    canvas.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || activePointer !== null) return;
        event.preventDefault();
        canvas.setPointerCapture(event.pointerId);
        activePointer = event.pointerId;
        previousPoint = point(event);
    }, options);
    canvas.addEventListener("pointermove", draw, options);
    canvas.addEventListener("pointerup", (event) => {
        draw(event);
        if (event.pointerId === activePointer) activePointer = null;
    }, options);
    canvas.addEventListener("lostpointercapture", (event) => {
        if (event.pointerId === activePointer) activePointer = null;
    }, options);

    predict.addEventListener("click", () => {
        submitted = true;
        status.textContent = "";
        setStateValue("png", canvas.toDataURL("image/png"));
    }, options);
    clear.addEventListener("click", () => {
        activePointer = null;
        context.clearRect(0, 0, canvas.width, canvas.height);
        updateButtons(false);
        status.textContent = "";
        if (submitted) setStateValue("png", null);
        submitted = false;
    }, options);

    if (canvas.dataset.hasInk === "true") {
        updateButtons(true);
    } else if (submitted) {
        // Restore the last submission if Streamlit recreated the canvas.
        restored = new Image();
        restored.onload = () => {
            if (!submitted || canvas.dataset.hasInk === "true") return;
            context.drawImage(restored, 0, 0, canvas.width, canvas.height);
            updateButtons(true);
        };
        restored.src = data.png;
    }

    return () => {
        listeners.abort();
        if (restored) restored.onload = null;
    };
}
