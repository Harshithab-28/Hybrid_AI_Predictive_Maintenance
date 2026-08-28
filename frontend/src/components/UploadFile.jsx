import { useRef, useState } from "react";

function UploadFile({ onFileSelect, loading }) {
  const inputRef = useRef(null);
  const [fileName, setFileName] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  const handleFile = (file) => {
    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".csv")) {
      alert("Please select a CSV file.");
      return;
    }

    setFileName(file.name);
    onFileSelect(file);
  };

  const handleInputChange = (event) => {
    const file = event.target.files?.[0];
    handleFile(file);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);

    const file = event.dataTransfer.files?.[0];
    handleFile(file);
  };

  return (
    <section className="upload-card">
      <div className="section-heading">
        <div>
          <span className="section-label">DATA INPUT</span>
          <h2>Upload Equipment Data</h2>
          <p>
            Upload a CSV sensor dataset to predict the remaining useful life
            of the equipment.
          </p>
        </div>
      </div>

      <div
        className={`upload-area ${isDragging ? "dragging" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
      >
        <div className="upload-icon">↑</div>

        <h3>
          {fileName ? fileName : "Drop your CSV file here"}
        </h3>

        <p>
          {fileName
            ? "File selected successfully"
            : "or choose a file from your computer"}
        </p>

        <button
          type="button"
          className="browse-button"
          onClick={() => inputRef.current?.click()}
          disabled={loading}
        >
          {loading ? "Processing..." : "Choose CSV File"}
        </button>

        <input
          ref={inputRef}
          type="file"
          accept=".csv"
          onChange={handleInputChange}
          hidden
        />
      </div>

      {loading && (
        <div className="loading-box">
          <span className="spinner"></span>
          <span>Analyzing equipment data...</span>
        </div>
      )}
    </section>
  );
}

export default UploadFile;