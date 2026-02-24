import React, { useState } from "react";
import axios from "axios";
import "./Upload.css";

function Upload() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);

  const handleSubmit = async () => {
    const formData = new FormData();
    formData.append("image", file);

    const response = await axios.post(
      "http://127.0.0.1:5000/predict",
      formData
    );

    setResult(response.data);
  };

  return (
    <div className="upload-container">
      <h1>Lung Disease Detection</h1>

      <input 
        type="file" 
        onChange={(e) => setFile(e.target.files[0])}
      />

      <br />

      <button onClick={handleSubmit}>Predict</button>

      {result && (
        <div className="result-box">
          <h2>Prediction: {result.prediction}</h2>
          <div className="confidence">
            Confidence: {(result.confidence * 100).toFixed(2)}%
          </div>
          <p>{result.guidance}</p>
        </div>
      )}
    </div>
  );
}

export default Upload;