import "./App.css";
import { useState } from "react";
import axios from "axios";

function App() {

    const [image, setImage] = useState(null);
    const [prediction, setPrediction] = useState(null);

    function handleImageChange(event) {
        setImage(event.target.files[0]);
    }

    async function predictDisease() {

        if (!image) {
            alert("Please select an image.");
            return;
        }

        const formData = new FormData();
        formData.append("file", image);

        try {

            const response = await axios.post(
                "http://127.0.0.1:8000/predict",
                formData
            );

            setPrediction(response.data);

        }

        catch(error){

            console.log(error);

            alert("Prediction Failed");

        }

    }

    return (

        <div className="container">

            <h1 className="title">
                🌿 Kloris
            </h1>

            <p className="subtitle">
                Potato Disease Detection
            </p>

            <div className="upload-box">

                <input
                    type="file"
                    accept="image/*"
                    onChange={handleImageChange}
                />

            </div>

            {
                image &&
                <img
                    src={URL.createObjectURL(image)}
                    className="preview-image"
                    alt=""
                />
            }

            <button
                className="predict-btn"
                onClick={predictDisease}
            >
                Predict
            </button>

            {
                prediction &&

                <div className="result">

                    <h2>
                        {prediction.class}
                    </h2>

                    <h3>
                        Confidence :
                        {" "}
                        {prediction.confidence}%
                    </h3>

                </div>

            }

        </div>

    );

}

export default App;