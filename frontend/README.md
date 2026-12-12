# Next.js frontend

The App Router application contains the search interface. It sends requests to same-origin Next.js route handlers, which forward them to the Python backend. Model calculations and dataset access stay in `backend/`.

```powershell
cd frontend
npm ci
npm run dev
```

Open http://127.0.0.1:3000. Start the Python backend on port 8000 in a separate terminal. To use another backend address, copy `.env.example` to `.env.local` and set `BACKEND_URL`, then restart Next.js.

```powershell
npm run typecheck
npm run build
npm start
```

Choose MPNet or NumPy TF-IDF, enter a programming question, and search. The page shows up to ten ranked posts with cosine scores and full body text behind “Read full post.” Search settings allow title/body weighting. Empty results, disconnected services, missing model data, and active searches have separate states.

Displayed backend time includes retrieval and body preparation. Browser rendering and network transfer are not included. Scores are shown as raw cosine values, not accuracy percentages.

The results disclosure pattern was informed by [21st.dev Search Tool](https://21st.dev/@serafimcloud/components/search-tool). The interface uses native disclosure controls and local CSS; no remote fonts or images are needed.
