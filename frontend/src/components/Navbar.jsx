function Navbar() {
  return (
    <nav className="navbar">
      <div className="navbar-brand">
        <div className="brand-icon">PM</div>

        <div>
          <h2>Predictive Maintenance</h2>
          <span>Intelligent Equipment Monitoring</span>
        </div>
      </div>

      <div className="navbar-status">
        <span className="status-dot"></span>
        System Online
      </div>
    </nav>
  );
}

export default Navbar;