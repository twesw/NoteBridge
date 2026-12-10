
import './App.css'

function App() {
  return (
    <div className="app">
      <aside className="sidebar">
        <h1 className="logo">NoteBridge</h1>

        <p className="menu-title">МЕНЮ</p>
        <nav>
          <a className="active" href="#">⌂ Главная</a>
          <a href="#">▤ Моя библиотека</a>
          <a href="#">⌕ Поиск</a>
        </nav>

        <p className="menu-title">МОИ ПРЕДМЕТЫ</p>
        <nav>
          <a href="#">📐 Математика</a>
          <a href="#">⚛ Физика</a>
          <a href="#">📖 Русский язык</a>
          <a href="#">💻 Информатика</a>
        </nav>

        <div className="sidebar-bottom">
          <span>Твоя база знаний</span>
          <p>Все материалы в одном месте.</p>
        </div>
      </aside>

      <main className="content">
        <header className="topbar">
          <span>Моя учебная библиотека</span>
          <div className="avatar">U</div>
        </header>

        <section className="welcome">
          <p className="greeting">РАДЫ ТЕБЯ ВИДЕТЬ!</p>
          <h2>Все твои знания —<br />в одном месте.</h2>
          <p>
            Загружай конспекты, сохраняй материалы
            и находи нужную информацию.
          </p>
          <button>＋ Добавить конспект</button>
        </section>

        <section className="subjects">
          <div className="section-heading">
            <h2>Мои предметы</h2>
            <span>Все предметы →</span>
          </div>

          <div className="subject-grid">
            <div className="subject-card">
              <span>📐</span>
              <h3>Математика</h3>
              <p>0 материалов</p>
            </div>

            <div className="subject-card">
              <span>⚛</span>
              <h3>Физика</h3>
              <p>0 материалов</p>
            </div>

            <div className="subject-card">
              <span>📖</span>
              <h3>Русский язык</h3>
              <p>0 материалов</p>
            </div>

            <div className="subject-card">
              <span>💻</span>
              <h3>Информатика</h3>
              <p>0 материалов</p>
            </div>
          </div>
        </section>
      </main>
    </div>
  )
}

export default App
