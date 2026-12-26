
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";

import { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";
import { getOcrQualityView } from "./ocrQuality";

const API = "http://127.0.0.1:8002";

const DEFAULT_SUBJECTS = [
  { name: "Математика", icon: "📐" },
  { name: "Физика", icon: "⚛️" },
  { name: "Русский язык", icon: "📖" },
  { name: "Информатика", icon: "💻" },
];

function getId(item) {
  return item.id || item.material_id || item.photo_id;
}

function getPhotoUrl(url) {
  if (!url) return "";
  return url.startsWith("http") ? url : `${API}${url}`;
}

function OcrQualityBlock({ quality }) {
  const view = getOcrQualityView(quality);

  if (!view) return null;

  return (
    <div
      className={`ocr-quality ocr-quality-${view.status}`}
      role={view.status === "failed" ? "alert" : "status"}
    >
      <strong className="ocr-quality-title">{view.title}</strong>

      {view.explanations.length > 0 && (
        <ul className="ocr-quality-reasons">
          {view.explanations.map((explanation) => (
            <li key={explanation}>{explanation}</li>
          ))}
        </ul>
      )}

      {view.note && <p className="ocr-quality-note">{view.note}</p>}
    </div>
  );
}

async function apiRequest(path, options = {}) {
  const response = await fetch(`${API}${path}`, options);

  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `Ошибка сервера: ${response.status}`);
  }

  if (response.status === 204) return null;
  return response.json();
}

function App() {
  const [page, setPage] = useState("home");

  const [subjects, setSubjects] = useState(() => {
    try {
      const saved = JSON.parse(
        localStorage.getItem("notebridge_subjects") || "[]"
      );

      if (!Array.isArray(saved)) return DEFAULT_SUBJECTS;

      const combined = [...DEFAULT_SUBJECTS];

      saved.forEach((subject) => {
        if (
          subject?.name &&
          !combined.some(
            (item) =>
              item.name.toLowerCase() === subject.name.toLowerCase()
          )
        ) {
          combined.push(subject);
        }
      });

      return combined;
    } catch {
      return DEFAULT_SUBJECTS;
    }
  });

  const [materials, setMaterials] = useState([]);
  const [photos, setPhotos] = useState([]);

  const [selectedSubject, setSelectedSubject] = useState(null);
  const [selectedMaterial, setSelectedMaterial] = useState(null);
  const [editingMaterial, setEditingMaterial] = useState(null);

  const [recognizedText, setRecognizedText] = useState("");
  const [suggestedSubject, setSuggestedSubject] = useState(null);
  const [processingError, setProcessingError] = useState("");
  const [ocrQuality, setOcrQuality] = useState(null);
  const [previewPhoto, setPreviewPhoto] = useState(null);

  const [assistantMessages, setAssistantMessages] = useState([]);
  const [assistantInput, setAssistantInput] = useState("");
  const [assistantLoading, setAssistantLoading] = useState(false);
  const [assistantError, setAssistantError] = useState("");

  const [form, setForm] = useState({
    title: "",
    subject: "",
    period: "",
    text: "",
    photo_ids: [],
  });

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const [newSubject, setNewSubject] = useState("");
  const [showSubjectInput, setShowSubjectInput] = useState(false);

  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deletePhotos, setDeletePhotos] = useState(false);
  const [photoToDelete, setPhotoToDelete] = useState(null);

  const fileInputRef = useRef(null);
  const assistantRequestIdRef = useRef(0);
  const assistantEndRef = useRef(null);

  const loadData = async () => {
    setLoading(true);
    setError("");

    try {
      const [materialsData, photosData] = await Promise.all([
        apiRequest("/materials"),
        apiRequest("/photos"),
      ]);

      const loadedMaterials = Array.isArray(materialsData)
        ? materialsData
        : materialsData?.materials || [];

      const loadedPhotos = Array.isArray(photosData)
        ? photosData
        : photosData?.photos || [];

      setMaterials(loadedMaterials);
      setPhotos(loadedPhotos);

      const invalidSubjects = ["string", "test", "null", "undefined"];

      const extraSubjects = loadedMaterials
        .map((item) => item.subject?.trim())
        .filter(
          (name) =>
            name &&
            !invalidSubjects.includes(name.toLowerCase())
        );

      setSubjects((current) => {
        const names = new Set(
          current.map((item) => item.name)
        );

        const additions = [...new Set(extraSubjects)]
          .filter((name) => !names.has(name))
          .map((name) => ({ name, icon: "📚" }));

        return [...current, ...additions];
      });
    } catch (err) {
      setError(
        `Не удалось загрузить данные. Проверь Backend на порту 8002. ${err.message}`
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  useEffect(() => {
    localStorage.setItem(
      "notebridge_subjects",
      JSON.stringify(subjects)
    );
  }, [subjects]);

  // Закрытие просмотра фотографии клавишей Escape
  useEffect(() => {
    if (!previewPhoto) return;

    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        setPreviewPhoto(null);
      }
    };

    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [previewPhoto]);

  useEffect(() => {
    if (page !== "assistant") return;

    assistantEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [page, assistantMessages, assistantLoading]);

  const subjectMaterials = useMemo(() => {
    if (!selectedSubject) return [];

    return materials.filter(
      (item) => item.subject === selectedSubject
    );
  }, [materials, selectedSubject]);

  const openNewMaterial = (subject = selectedSubject || "") => {
    setEditingMaterial(null);
    setSelectedMaterial(null);
    setRecognizedText("");
    setSuggestedSubject(null);
    setProcessingError("");
    setOcrQuality(null);

    setForm({
      title: "",
      subject,
      period: "",
      text: "",
      photo_ids: [],
    });

    setError("");
    setSuccess("");
    setPage("editor");
  };

  const openEditMaterial = (material) => {
    setSelectedMaterial(material);
    setPage("view");
    setError("");
    setSuggestedSubject(null);
  };

  const startEditingMaterial = () => {
    if (!selectedMaterial) return;

    const material = selectedMaterial;

    setEditingMaterial(material);
    setRecognizedText(material.recognized_text || "");
    setSuggestedSubject(null);
    setProcessingError("");
    setOcrQuality(null);

    setForm({
      title: material.title || "",
      subject: material.subject || "",
      period: material.period || "",
      text: material.text || "",
      photo_ids: material.photo_ids || [],
    });

    setError("");
    setSuccess("");
    setPage("editor");
  };

  const handleUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setUploading(true);
    setError("");
    setSuccess("");
    setSuggestedSubject(null);
    setProcessingError("");
    setOcrQuality(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      formData.append(
        "subjects",
        JSON.stringify(subjects.map((subject) => subject.name))
      );

      const data = await apiRequest("/upload", {
        method: "POST",
        body: formData,
      });

      const photoId = data.photo_id || data.id;

      const recognized = data.recognized_text || "";
      const processed = data.processed_text || recognized;

      setRecognizedText(recognized);

      const suggestion = data.suggested_subject || null;

      setSuggestedSubject(
        suggestion &&
          subjects.some((subject) => subject.name === suggestion)
          ? suggestion
          : null
      );

      setProcessingError(
        data.processing_error || data.ocr_error || ""
      );
      setOcrQuality(data.ocr_quality ?? null);

      setForm((current) => ({
        ...current,
        text: processed || current.text,
        photo_ids: photoId
          ? [...new Set([...current.photo_ids, photoId])]
          : current.photo_ids,
      }));

      await loadData();

      setSuccess(
        "Фотография загружена. Проверь распознанный текст, выбери предмет и введи название конспекта."
      );
    } catch (err) {
      setError(`Не удалось загрузить фотографию: ${err.message}`);
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  };

  const saveMaterial = async (event) => {
    event.preventDefault();

    if (!form.title.trim()) {
      setError("Введи название конспекта.");
      return;
    }

    if (!form.subject) {
      setError("Выбери предмет.");
      return;
    }

    if (!form.text.trim()) {
      setError("Добавь текст конспекта или загрузи фотографию.");
      return;
    }

    setSaving(true);
    setError("");

    const payload = {
      title: form.title.trim(),
      subject: form.subject,
      period: form.period.trim(),
      text: form.text,
      recognized_text: recognizedText,
      photo_ids: form.photo_ids,
    };

    try {
      if (editingMaterial) {
        const id = getId(editingMaterial);

        await apiRequest(`/materials/${id}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      } else {
        await apiRequest("/materials", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }

      await loadData();

      setEditingMaterial(null);
      setSuggestedSubject(null);
      setPage(selectedSubject ? "subject" : "library");
      setSuccess("Конспект сохранён.");
    } catch (err) {
      setError(`Не удалось сохранить конспект: ${err.message}`);
    } finally {
      setSaving(false);
    }
  };

  const confirmDeleteMaterial = async () => {
    if (!deleteTarget) return;

    try {
      const id = getId(deleteTarget);

      await apiRequest(
        `/materials/${id}?delete_photos=${deletePhotos}`,
        { method: "DELETE" }
      );

      setDeleteTarget(null);
      setDeletePhotos(false);

      await loadData();
    } catch (err) {
      setError(`Не удалось удалить конспект: ${err.message}`);
      setDeleteTarget(null);
    }
  };

  const confirmDeletePhoto = async () => {
    if (!photoToDelete) return;

    try {
      await apiRequest(`/photos/${getId(photoToDelete)}`, {
        method: "DELETE",
      });

      setPhotoToDelete(null);
      await loadData();
    } catch (err) {
      setError(`Не удалось удалить фотографию: ${err.message}`);
      setPhotoToDelete(null);
    }
  };

  const sendAssistantMessage = async (event) => {
    if (event) event.preventDefault();

    const message = assistantInput.trim();

    if (!message || assistantLoading) return;

    const history = assistantMessages.slice(-8).map((item) => ({
      role: item.role,
      content: item.content,
    }));

    const requestId = assistantRequestIdRef.current + 1;
    assistantRequestIdRef.current = requestId;

    setAssistantMessages((current) => [
      ...current,
      { role: "user", content: message },
    ]);
    setAssistantInput("");
    setAssistantError("");
    setAssistantLoading(true);

    try {
      const data = await apiRequest("/assistant/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, history }),
      });

      if (assistantRequestIdRef.current !== requestId) return;

      setAssistantMessages((current) => [
        ...current,
        {
          role: "assistant",
          content: data.answer || "",
          sources: Array.isArray(data.sources) ? data.sources : [],
          insufficientInformation: Boolean(data.insufficient_information),
        },
      ]);
    } catch (err) {
      if (assistantRequestIdRef.current !== requestId) return;

      setAssistantError(
        `Не удалось получить ответ ассистента: ${err.message}`
      );
    } finally {
      if (assistantRequestIdRef.current === requestId) {
        setAssistantLoading(false);
      }
    }
  };

  const startNewAssistantDialog = () => {
    assistantRequestIdRef.current += 1;
    setAssistantMessages([]);
    setAssistantInput("");
    setAssistantError("");
    setAssistantLoading(false);
  };

  const openAssistantSource = (source) => {
    const material = materials.find(
      (item) => getId(item) === source.id
    );

    if (!material) {
      setAssistantError(
        "Материал-источник не найден. Возможно, он был удалён."
      );
      return;
    }

    setAssistantError("");
    openEditMaterial(material);
  };

  const addSubject = (event) => {
    event.preventDefault();

    const name = newSubject.trim();
    if (!name) return;

    if (
      subjects.some(
        (item) => item.name.toLowerCase() === name.toLowerCase()
      )
    ) {
      setError("Такой предмет уже есть.");
      return;
    }

    setSubjects((current) => [
      ...current,
      { name, icon: "📚" },
    ]);

    setNewSubject("");
    setShowSubjectInput(false);
    setError("");
  };

  const deleteSubject = (name) => {
    const subjectMaterials = materials.filter(
      (item) => item.subject === name
    );

    if (subjectMaterials.length > 0) {
      setError(
        `Нельзя удалить предмет «${name}»: сначала удали или перенеси его конспекты.`
      );
      return;
    }


const confirmed = window.confirm(
  `Вы уверены, что хотите удалить предмет «${name}»?`
);

if (!confirmed) return;

    setSubjects((current) =>
      current.filter((subject) => subject.name !== name)
    );

    setError("");
    setSuccess(`Предмет «${name}» удалён.`);
  };

  const navigate = (nextPage) => {
    setPage(nextPage);
    setSelectedSubject(null);
    setEditingMaterial(null);
    setSelectedMaterial(null);
    setError("");
    setSuccess("");
  };

  const openSubject = (name) => {
    setSelectedSubject(name);
    setPage("subject");
    setError("");
  };

  const getSubjectIcon = (name) =>
    subjects.find((item) => item.name === name)?.icon || "📚";

  const linkedPhotos = (material) =>
    photos.filter((photo) =>
      (material.photo_ids || []).includes(getId(photo))
    );

  return (
    <div className="app">
      <aside className="sidebar">
        <h1 className="logo">NoteBridge</h1>

        <p className="menu-title">МЕНЮ</p>

        <nav>
          <button
            className={page === "home" ? "nav-link active" : "nav-link"}
            onClick={() => navigate("home")}
          >
            <span>⌂</span> Главная
          </button>

          <button
            className={
              page === "library" || page === "subject"
                ? "nav-link active"
                : "nav-link"
            }
            onClick={() => navigate("library")}
          >
            <span>▤</span> Моя библиотека
          </button>

          <button
            className={page === "archive" ? "nav-link active" : "nav-link"}
            onClick={() => navigate("archive")}
          >
            <span>▧</span> Архив фотографий
          </button>

          <button
            className={page === "assistant" ? "nav-link active" : "nav-link"}
            onClick={() => navigate("assistant")}
          >
            <span>💬</span> AI-ассистент
          </button>
        </nav>

        <div className="sidebar-bottom">
          <strong>Твои знания — в одном месте</strong>
          <p>
            Сохраняй конспекты, редактируй их и возвращайся к ним в любое время.
          </p>
        </div>
      </aside>

      <main className="content">
        <header className="topbar">
          <span>Личная библиотека учебных материалов</span>
          <div className="avatar">N</div>
        </header>

        <div className="main-content">
          {error && (
            <div className="notice error-notice">
              {error}
              <button onClick={() => setError("")}>×</button>
            </div>
          )}

          {success && (
            <div className="notice success-notice">
              {success}
              <button onClick={() => setSuccess("")}>×</button>
            </div>
          )}

          {loading ? (
            <div className="empty-state">
              <h3>Загружаем библиотеку...</h3>
            </div>
          ) : (
            <>
              {page === "home" && (
                <>
                  <section className="welcome">
                    <span className="greeting">
                      ТВОЯ УЧЕБНАЯ БИБЛИОТЕКА
                    </span>
                    <h2>Все конспекты в одном месте</h2>
                    <p>
                      Загружай фотографии рукописных записей, превращай их
                      в цифровые конспекты и организуй свои знания.
                    </p>
                    <button onClick={() => openNewMaterial()}>
                      + Добавить конспект
                    </button>
                  </section>

                  <section className="subjects">
                    <div className="section-heading">
                      <div>
                        <h2>Мои предметы</h2>
                        <span>
                          Выбери предмет, чтобы открыть конспекты
                        </span>
                      </div>

                      <button
                        className="secondary-button"
                        onClick={() =>
                          setShowSubjectInput((value) => !value)
                        }
                      >
                        + Предмет
                      </button>
                    </div>

                    {showSubjectInput && (
                      <form
                        className="new-subject-form"
                        onSubmit={addSubject}
                      >
                        <input
                          value={newSubject}
                          onChange={(event) =>
                            setNewSubject(event.target.value)
                          }
                          placeholder="Название предмета"
                        />
                        <button type="submit">Добавить</button>
                      </form>
                    )}

                    <div className="subject-grid">
                      {subjects.map((subject) => {
                        const count = materials.filter(
                          (item) => item.subject === subject.name
                        ).length;

                        return (
                          <div
                            className="subject-card-wrapper"
                            key={subject.name}
                          >
                            <button
                              className="subject-card clickable-card"
                              onClick={() => openSubject(subject.name)}
                            >
                              <span>{subject.icon}</span>
                              <h3>{subject.name}</h3>
                              <p>
                                {count}{" "}
                                {count === 1 ? "конспект" : "конспектов"}
                              </p>
                            </button>

                            <button
                              className="delete-subject-button"
                              type="button"
                              title="Удалить предмет"
                              onClick={() => deleteSubject(subject.name)}
                            >
                              ×
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  </section>
                </>
              )}

              {page === "library" && (
                <section className="page-section">
                  <div className="section-heading">
                    <div>
                      <h1>Моя библиотека</h1>
                      <p>Все сохранённые цифровые конспекты</p>
                    </div>

                    <button onClick={() => openNewMaterial()}>
                      + Добавить конспект
                    </button>
                  </div>

                  {materials.length === 0 ? (
                    <EmptyState
                      title="Здесь пока нет конспектов"
                      text="Загрузи фотографию записей и создай свой первый цифровой конспект."
                      buttonText="Добавить конспект"
                      onClick={() => openNewMaterial()}
                    />
                  ) : (
                    <div className="materials-grid">
                      {materials.map((material) => (
                        <MaterialCard
                          key={getId(material)}
                          material={material}
                          icon={getSubjectIcon(material.subject)}
                          onOpen={() => openEditMaterial(material)}
                          onDelete={() => setDeleteTarget(material)}
                        />
                      ))}
                    </div>
                  )}
                </section>
              )}

              {page === "subject" && (
                <section className="page-section">
                  <button
                    className="back-button"
                    onClick={() => setPage("home")}
                  >
                    ← Назад к предметам
                  </button>

                  <div className="section-heading subject-page-heading">
                    <div>
                      <h1>
                        {getSubjectIcon(selectedSubject)} {selectedSubject}
                      </h1>
                      <p>Конспекты по предмету</p>
                    </div>

                    <button
                      onClick={() => openNewMaterial(selectedSubject)}
                    >
                      + Добавить конспект
                    </button>
                  </div>

                  {subjectMaterials.length === 0 ? (
                    <EmptyState
                      title="Пока нет конспектов"
                      text="Добавь первый конспект по этому предмету."
                      buttonText="Добавить конспект"
                      onClick={() => openNewMaterial(selectedSubject)}
                    />
                  ) : (
                    <div className="materials-grid">
                      {subjectMaterials.map((material) => (
                        <MaterialCard
                          key={getId(material)}
                          material={material}
                          icon={getSubjectIcon(material.subject)}
                          onOpen={() => openEditMaterial(material)}
                          onDelete={() => setDeleteTarget(material)}
                        />
                      ))}
                    </div>
                  )}
                </section>
              )}

              {page === "view" && selectedMaterial && (
                <section className="page-section view-page">
                  <button
                    className="back-button"
                    onClick={() =>
                      setPage(selectedSubject ? "subject" : "library")
                    }
                  >
                    ← Назад к конспектам
                  </button>

                  <div className="view-header">
                    <div>
                      <span className="view-subject">
                        {getSubjectIcon(selectedMaterial.subject)}{" "}
                        {selectedMaterial.subject || "Предмет не указан"}
                      </span>

                      <h1>{selectedMaterial.title}</h1>

                      {selectedMaterial.period && (
                        <p>
                          Период обучения: {selectedMaterial.period}
                        </p>
                      )}
                    </div>

                    <button onClick={startEditingMaterial}>
                      ✎ Редактировать
                    </button>
                  </div>

                  <div className="view-text">
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm, remarkMath]}
                      rehypePlugins={[rehypeKatex]}
                    >
                      {selectedMaterial.text ||
                        "В этом конспекте пока нет текста."}
                    </ReactMarkdown>
                  </div>

                  <section className="view-photos">
                    <h2>Оригинальные фотографии</h2>

                    {linkedPhotos(selectedMaterial).length === 0 ? (
                      <p>
                        К этому конспекту пока не прикреплены фотографии.
                      </p>
                    ) : (
                      <div className="view-photo-grid">
                        {linkedPhotos(selectedMaterial).map((photo) => (
                          <button
                            type="button"
                            key={getId(photo)}
                            className="view-photo-link"
                            onClick={() => setPreviewPhoto(photo)}
                          >
                            <img
                              src={getPhotoUrl(photo.url)}
                              alt={
                                photo.original_filename ||
                                "Оригинал конспекта"
                              }
                            />
                            <span>
                              {photo.original_filename ||
                                photo.filename ||
                                "Открыть фотографию"}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </section>
                </section>
              )}

              {page === "editor" && (
                <section className="page-section editor-page">
                  <button
                    className="back-button"
                    onClick={() =>
                      setPage(selectedSubject ? "subject" : "library")
                    }
                  >
                    ← Назад
                  </button>

                  <h1>
                    {editingMaterial
                      ? "Редактирование конспекта"
                      : "Новый конспект"}
                  </h1>

                  <p className="page-description">
                    Загрузи фотографию или введи текст самостоятельно.
                  </p>

                  <form className="editor-form" onSubmit={saveMaterial}>
                    <label>
                      Название конспекта
                      <input
                        value={form.title}
                        onChange={(event) =>
                          setForm({
                            ...form,
                            title: event.target.value,
                          })
                        }
                        placeholder="Например, Законы Ньютона"
                      />
                    </label>

                    <div className="form-row">
                      <label>
                        Предмет
                        <select
                          value={form.subject}
                          onChange={(event) =>
                            setForm({
                              ...form,
                              subject: event.target.value,
                            })
                          }
                        >
                          <option value="">Выбери предмет</option>

                          {subjects.map((subject) => (
                            <option
                              key={subject.name}
                              value={subject.name}
                            >
                              {subject.name}
                            </option>
                          ))}
                        </select>
                      </label>

                      {suggestedSubject &&
                        suggestedSubject !== form.subject && (
                          <div className="subject-suggestion">
                            <span>
                              ИИ предполагает:{" "}
                              <strong>{suggestedSubject}</strong>
                            </span>

                            <button
                              type="button"
                              onClick={() =>
                                setForm((current) => ({
                                  ...current,
                                  subject: suggestedSubject,
                                }))
                              }
                            >
                              Использовать
                            </button>
                          </div>
                        )}

                      <label>
                        Период обучения
                        <input
                          value={form.period}
                          onChange={(event) =>
                            setForm({
                              ...form,
                              period: event.target.value,
                            })
                          }
                          placeholder="Например, 11 класс"
                        />
                      </label>
                    </div>

                    <div className="upload-panel">
                      <div>
                        <strong>
                          Фотография рукописного конспекта
                        </strong>
                        <p>Поддерживаются JPG, PNG и WEBP.</p>
                      </div>

                      <button
                        type="button"
                        className="secondary-button"
                        disabled={uploading}
                        onClick={() => fileInputRef.current?.click()}
                      >
                        {uploading
                          ? "Распознаём..."
                          : "Загрузить фотографию"}
                      </button>

                      <input
                        ref={fileInputRef}
                        type="file"
                        accept="image/jpeg,image/png,image/webp"
                        hidden
                        onChange={handleUpload}
                      />
                    </div>

                    {form.photo_ids.length > 0 && (
                      <p className="attached-info">
                        Прикреплено фотографий: {form.photo_ids.length}
                      </p>
                    )}

                    {processingError && (
                      <p className="notice error-notice">
                        Ошибка обработки: {processingError}
                      </p>
                    )}

                    <OcrQualityBlock quality={ocrQuality} />

                    <label>
                      Текст конспекта
                      <textarea
                        className="editor-textarea"
                        value={form.text}
                        onChange={(event) =>
                          setForm({
                            ...form,
                            text: event.target.value,
                          })
                        }
                        placeholder="Здесь появится распознанный текст. Его можно свободно редактировать..."
                      />
                    </label>

                    <div className="editor-actions">
                      <button type="submit" disabled={saving}>
                        {saving ? "Сохраняем..." : "Сохранить конспект"}
                      </button>

                      <button
                        type="button"
                        className="secondary-button"
                        onClick={() =>
                          setPage(
                            selectedSubject ? "subject" : "library"
                          )
                        }
                      >
                        Отмена
                      </button>
                    </div>
                  </form>
                </section>
              )}

              {page === "archive" && (
                <section className="page-section">
                  <div className="section-heading">
                    <div>
                      <h1>Архив фотографий</h1>
                      <p>
                        Оригиналы загруженных рукописных страниц
                      </p>
                    </div>
                  </div>

                  {photos.length === 0 ? (
                    <EmptyState
                      title="Архив пока пуст"
                      text="Оригинальные фотографии появятся здесь после загрузки."
                    />
                  ) : (
                    <div className="photo-grid">
                      {photos.map((photo) => (
                        <div
                          className="photo-card"
                          key={getId(photo)}
                        >
                          <button
                            type="button"
                            className="archive-photo-preview"
                            onClick={() => setPreviewPhoto(photo)}
                          >
                            <img
                              src={getPhotoUrl(photo.url)}
                              alt={
                                photo.original_filename ||
                                "Фотография конспекта"
                              }
                            />
                          </button>

                          <div className="photo-card-info">
                            <strong>
                              {photo.original_filename ||
                                photo.filename ||
                                "Фотография"}
                            </strong>

                            <span>
                              {photo.material_id
                                ? "Связана с конспектом"
                                : "Не связана с конспектом"}
                            </span>

                            <button
                              className="danger-text-button"
                              onClick={() => setPhotoToDelete(photo)}
                            >
                              Удалить фотографию
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              )}

              {page === "assistant" && (
                <section className="page-section assistant-page">
                  <div className="section-heading assistant-heading">
                    <div>
                      <h1>AI-ассистент</h1>
                      <p>
                        Вопросы по твоим сохранённым конспектам
                      </p>
                    </div>

                    {(assistantMessages.length > 0 ||
                      assistantLoading) && (
                      <button
                        type="button"
                        className="secondary-button"
                        onClick={startNewAssistantDialog}
                      >
                        + Новый диалог
                      </button>
                    )}
                  </div>

                  <p className="assistant-info">
                    Ассистент отвечает только по материалам твоей личной
                    библиотеки и указывает использованные конспекты.
                    Если информации недостаточно, он сообщит об этом.
                  </p>

                  {assistantError && (
                    <div className="notice error-notice">
                      {assistantError}
                      <button
                        type="button"
                        onClick={() => setAssistantError("")}
                      >
                        ×
                      </button>
                    </div>
                  )}

                  {assistantMessages.length === 0 &&
                  !assistantLoading ? (
                    <div className="assistant-empty">
                      <span>💬</span>
                      <h3>Начни диалог</h3>
                      <p>
                        Задай вопрос по своим конспектам — например,
                        о теме, формуле или определении из сохранённых
                        материалов.
                      </p>
                    </div>
                  ) : (
                    <div className="assistant-chat">
                      {assistantMessages.map((message, index) => (
                        <div
                          className={`assistant-message ${message.role}`}
                          key={`${message.role}-${index}`}
                        >
                          <div className="assistant-message-bubble">
                            {message.role === "assistant" ? (
                              <div className="assistant-message-text">
                                <ReactMarkdown
                                  remarkPlugins={[remarkGfm, remarkMath]}
                                  rehypePlugins={[rehypeKatex]}
                                >
                                  {message.content}
                                </ReactMarkdown>
                              </div>
                            ) : (
                              <p className="assistant-user-text">
                                {message.content}
                              </p>
                            )}
                          </div>

                          {message.role === "assistant" &&
                            message.sources?.length > 0 && (
                              <div className="assistant-sources">
                                <span className="assistant-sources-title">
                                  Источники
                                </span>

                                <div className="assistant-source-grid">
                                  {message.sources.map((source) => (
                                    <button
                                      type="button"
                                      className="assistant-source-card"
                                      key={source.id}
                                      onClick={() =>
                                        openAssistantSource(source)
                                      }
                                    >
                                      <strong>
                                        {source.title || "Без названия"}
                                      </strong>

                                      {(source.subject ||
                                        source.period) && (
                                        <span className="assistant-source-meta">
                                          {[
                                            source.subject,
                                            source.period,
                                          ]
                                            .filter(Boolean)
                                            .join(" · ")}
                                        </span>
                                      )}

                                      {source.snippet && (
                                        <span className="assistant-source-snippet">
                                          {source.snippet}
                                        </span>
                                      )}
                                    </button>
                                  ))}
                                </div>
                              </div>
                            )}
                        </div>
                      ))}

                      {assistantLoading && (
                        <div className="assistant-message assistant">
                          <div className="assistant-message-bubble assistant-loading-bubble">
                            <span className="assistant-loading-dot" />
                            <span className="assistant-loading-dot" />
                            <span className="assistant-loading-dot" />
                          </div>
                        </div>
                      )}

                      <div ref={assistantEndRef} />
                    </div>
                  )}

                  <form
                    className="assistant-composer"
                    onSubmit={sendAssistantMessage}
                  >
                    <textarea
                      value={assistantInput}
                      onChange={(event) =>
                        setAssistantInput(event.target.value)
                      }
                      onKeyDown={(event) => {
                        if (event.key === "Enter" && !event.shiftKey) {
                          event.preventDefault();

                          if (
                            assistantInput.trim() &&
                            !assistantLoading
                          ) {
                            sendAssistantMessage();
                          }
                        }
                      }}
                      placeholder="Например: объясни тему из моего конспекта..."
                      rows={2}
                      maxLength={4000}
                    />

                    <button
                      type="submit"
                      disabled={
                        assistantLoading || !assistantInput.trim()
                      }
                    >
                      {assistantLoading
                        ? "Думаю..."
                        : "Отправить"}
                    </button>
                  </form>
                </section>
              )}
            </>
          )}
        </div>
      </main>

      {deleteTarget && (
        <div className="modal-overlay">
          <div className="modal">
            <h2>Удалить конспект?</h2>

            <p>
              Конспект «{deleteTarget.title}» будет удалён.
              Что сделать с фотографиями, связанными с ним?
            </p>

            <label className="modal-option">
              <input
                type="radio"
                checked={!deletePhotos}
                onChange={() => setDeletePhotos(false)}
              />
              Оставить фотографии в архиве
            </label>

            <label className="modal-option">
              <input
                type="radio"
                checked={deletePhotos}
                onChange={() => setDeletePhotos(true)}
              />
              Удалить также связанные фотографии
            </label>

            <div className="modal-actions">
              <button
                className="danger-button"
                onClick={confirmDeleteMaterial}
              >
                Удалить
              </button>

              <button
                className="secondary-button"
                onClick={() => setDeleteTarget(null)}
              >
                Отмена
              </button>
            </div>
          </div>
        </div>
      )}

      {photoToDelete && (
        <div className="modal-overlay">
          <div className="modal">
            <h2>Удалить фотографию?</h2>

            <p>
              Оригинал будет удалён из архива. Цифровой конспект,
              если он связан с этой фотографией, останется.
            </p>

            <div className="modal-actions">
              <button
                className="danger-button"
                onClick={confirmDeletePhoto}
              >
                Удалить фотографию
              </button>

              <button
                className="secondary-button"
                onClick={() => setPhotoToDelete(null)}
              >
                Отмена
              </button>
            </div>
          </div>
        </div>
      )}

      {previewPhoto && (
        <div
          className="photo-preview-overlay"
          onClick={() => setPreviewPhoto(null)}
        >
          <button
            type="button"
            className="photo-preview-close"
            onClick={() => setPreviewPhoto(null)}
            aria-label="Закрыть фотографию"
          >
            ×
          </button>

          <img
            src={getPhotoUrl(previewPhoto.url)}
            alt={
              previewPhoto.original_filename || "Фотография конспекта"
            }
            className="photo-preview-image"
            onClick={(event) => event.stopPropagation()}
          />
        </div>
      )}
    </div>
  );
}

function MaterialCard({ material, icon, onOpen, onDelete }) {
  return (
    <article className="material-card">
      <button className="material-card-main" onClick={onOpen}>
        <span className="material-icon">{icon}</span>

        <h3>{material.title || "Без названия"}</h3>

        <p>{material.subject || "Предмет не указан"}</p>

        {material.period && (
          <span className="period-label">{material.period}</span>
        )}

        <span className="material-preview">
          {(material.text || "").slice(0, 130) || "Нет текста"}
          {(material.text || "").length > 130 ? "..." : ""}
        </span>
      </button>

      <div className="material-card-actions">
        <button onClick={onOpen}>Открыть</button>

        <button
          className="danger-text-button"
          onClick={onDelete}
        >
          Удалить
        </button>
      </div>
    </article>
  );
}

function EmptyState({ title, text, buttonText, onClick }) {
  return (
    <div className="empty-state">
      <span>📚</span>
      <h3>{title}</h3>
      <p>{text}</p>

      {buttonText && onClick && (
        <button onClick={onClick}>{buttonText}</button>
      )}
    </div>
  );
}

export default App;
