import React from "react";

function Result({ data }) {
  return (
    <div style={{ marginTop: "30px" }}>
      <h2>Prediction: {data.prediction}</h2>
      <p>Confidence: {(data.confidence * 100).toFixed(2)}%</p>
      <p>Guidance: {data.guidance}</p>
    </div>
  );
}

export default Result;